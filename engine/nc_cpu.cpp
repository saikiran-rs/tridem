// engine/nc_cpu.cpp - see nc_cpu.hpp
#include "nc_cpu.hpp"

#include <climits>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

// The int8 expert path: AVX-512BW (Skylake-X, Ice Lake, Zen 4/5) or AVX2 + FMA + F16C (Haswell and newer, Zen 1-3).
// Both quantize the activations the same way and compute the same integer block dots; only the float accumulation
// order differs.  Anything older uses the scalar float path.
#if defined(__AVX512BW__)
#define NC_I8_AVX512 1
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define NC_I8_AVX2 1
#endif
#if defined(NC_I8_AVX512) || defined(NC_I8_AVX2)
#define NC_I8 1
#endif

namespace nc {

const char* cpu_path() {
#if defined(NC_I8_AVX512)
    return "avx512";
#elif defined(NC_I8_AVX2)
    return "avx2";
#else
    return "scalar";
#endif
}

namespace {
const float KV[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

const float NUM[6] = {7.27309195e-11f, 1.56007822e-07f, 4.9142464e-05f, 0.00467836257f, 0.142857143f, 1.f};   // highest power of y^2 first
const float DEN[6] = {4.80024068e-09f, 3.27616427e-06f, 0.000550395597f, 0.030075188f, 0.476190476f, 1.f};
inline float relu2c(float x) {
    if (x <= 0.f) return 0.f;
    x = RELU_CLAMP * std::tanh(x / RELU_CLAMP);
    x = x > 0.f ? x : 0.f;
    return x * x;
}

// relu2c over n values (a multiple of 16).  tanh is Lambert's continued fraction, eleven levels deep, capped at 1:
// tanh y = y P(y^2) / Q(y^2), at most 5e-7 off
inline void relu2c_rows(float* v, int n) {
    constexpr float I = 1.f / RELU_CLAMP;
#if defined(__AVX512F__)
    const __m512 one = _mm512_set1_ps(1.f), top = _mm512_set1_ps(12.f);
    for (int i = 0; i < n; i += 16) {
        const __m512 y = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(v + i), _mm512_set1_ps(I)), _mm512_setzero_ps()), top), z = _mm512_mul_ps(y, y);
        __m512 p = _mm512_fmadd_ps(z, _mm512_set1_ps(NUM[0]), _mm512_set1_ps(NUM[1])), q = _mm512_fmadd_ps(z, _mm512_set1_ps(DEN[0]), _mm512_set1_ps(DEN[1]));
        for (int k = 2; k < 6; ++k) { p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(NUM[k])); q = _mm512_fmadd_ps(q, z, _mm512_set1_ps(DEN[k])); }
        const __m512 t = _mm512_mul_ps(_mm512_min_ps(_mm512_div_ps(_mm512_mul_ps(y, p), q), one), _mm512_set1_ps(RELU_CLAMP));
        _mm512_storeu_ps(v + i, _mm512_mul_ps(t, t));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 one = _mm256_set1_ps(1.f), top = _mm256_set1_ps(12.f);
    for (int i = 0; i < n; i += 8) {
        const __m256 y = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(v + i), _mm256_set1_ps(I)), _mm256_setzero_ps()), top), z = _mm256_mul_ps(y, y);
        __m256 p = _mm256_fmadd_ps(z, _mm256_set1_ps(NUM[0]), _mm256_set1_ps(NUM[1])), q = _mm256_fmadd_ps(z, _mm256_set1_ps(DEN[0]), _mm256_set1_ps(DEN[1]));
        for (int k = 2; k < 6; ++k) { p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(NUM[k])); q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(DEN[k])); }
        const __m256 t = _mm256_mul_ps(_mm256_min_ps(_mm256_div_ps(_mm256_mul_ps(y, p), q), one), _mm256_set1_ps(RELU_CLAMP));
        _mm256_storeu_ps(v + i, _mm256_mul_ps(t, t));
    }
#else
    for (int i = 0; i < n; ++i) v[i] = relu2c(v[i]);
#endif
}

// acc[k] += row . x[k] for row r of a half (nb blocks) in any format, from the reference decoder: the path without SIMD
inline void row_dot_any(int f, const uint8_t* half, int64_t r, int nb, const float* const* x, int nt, float* acc) {
    for (int b = 0; b < nb; ++b) {
        float w[32]; half_block_f32(f, half, r * nb + b, w);
        for (int k = 0; k < nt; ++k) { const float* xv = x[k] + b * 32; float d = 0.f; for (int j = 0; j < 32; ++j) d += w[j] * xv[j]; acc[k] += d; }
    }
}

// dot of one repacked MXFP4 row (nb blocks: 16 bytes of nibbles each in q, the e8m0 scales in sc) with nt float vectors
// x[k] (each nb*32 long); acc[k] += row . x[k].  Nibble j of a block's byte i: low = value i, high = value 16 + i.
inline void row_dot(const uint8_t* q, const uint8_t* sc, int nb, const float* const* x, int nt, float* acc) {
#if defined(__AVX512F__)
    const __m512 tab = _mm512_loadu_ps(KV);
    const __m512i m4 = _mm512_set1_epi32(15);
    __m512 a[MAXT_CPU];
    for (int k = 0; k < nt; ++k) a[k] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m512 s = _mm512_set1_ps(e8m0_half(sc[b]));
        const __m512i qi = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (q + (size_t) b * 16)));
        const __m512 lo = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(qi, m4), tab), s);
        const __m512 hi = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(qi, 4), tab), s);
        for (int k = 0; k < nt; ++k) {
            const float* xv = x[k] + b * 32;
            a[k] = _mm512_fmadd_ps(lo, _mm512_loadu_ps(xv), a[k]);
            a[k] = _mm512_fmadd_ps(hi, _mm512_loadu_ps(xv + 16), a[k]);
        }
    }
    for (int k = 0; k < nt; ++k) acc[k] += _mm512_reduce_add_ps(a[k]);
#else
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = q + (size_t) b * 16;
        const float s = e8m0_half(sc[b]);
        for (int k = 0; k < nt; ++k) {
            const float* xv = x[k] + b * 32;
            float d = 0.f;
            for (int j = 0; j < 16; ++j) d += KV[blk[j] & 15] * xv[j] + KV[blk[j] >> 4] * xv[16 + j];
            acc[k] += s * d;
        }
    }
#endif
}

// the codebooks of IQ3_XXS and IQ3_S as 4 magnitudes per number
inline const int32_t* grid_bytes(int f) {
    static const std::vector<int32_t> t = [] {
        std::vector<int32_t> v(768);
        for (int i = 0; i < 768; ++i) {
            const int lv = i < 256 ? GRID_IQ3XXS[i] : GRID_IQ3S[i - 256]; uint32_t w = 0;
            for (int j = 0; j < 4; ++j) w |= (uint32_t) EXP_LEVEL[i < 256 ? EF_IQ3XXS : EF_IQ3S][(lv >> (3 * j)) & 7] << (8 * j);
            v[(size_t) i] = (int32_t) w;
        }
        return v;
    }();
    return t.data() + (f == EF_IQ3S ? 256 : 0);
}
// the codebooks of 8 values as bytes: magnitudes of IQ2_* (signs are stored apart), g + 1 for IQ1_S's g = -1, 0, 1
inline const int64_t* grid8_bytes(int f) {
    static const std::vector<int64_t> t = [] {
        std::vector<int64_t> v;
        auto add = [&](const uint16_t* g, int n, const int8_t* lev) { for (int i = 0; i < n; ++i) { uint64_t w = 0; for (int j = 0; j < 8; ++j) w |= (uint64_t) (uint8_t) lev[(g[i] >> (2 * j)) & 3] << (8 * j); v.push_back((int64_t) w); } };
        static const int8_t code[4] = {0, 1, 2, 3};
        add(GRID_IQ2S, 1024, EXP_LEVEL[EF_IQ2S]); add(GRID_IQ2XS, 512, EXP_LEVEL[EF_IQ2XS]); add(GRID_IQ2XXS, 256, EXP_LEVEL[EF_IQ2XXS]); add(GRID_IQ1S, 2048, code);
        return v;
    }();
    return t.data() + (f == EF_IQ2S ? 0 : f == EF_IQ2XS ? 1024 : f == EF_IQ2XXS ? 1536 : 1792);
}
inline uint16_t load_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
#if defined(__AVX2__)
// a super-block's scale factors 2 n + 1 for its 16 half-blocks
template<int F> inline __m128i g8_scales(const uint8_t* half, int64_t s) {
    __m128i n;
    const __m128i m4 = _mm_set1_epi8(15);
    if constexpr (F == EF_IQ1S) {
        const __m128i w = _mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*) (half + G8_SGN + s * 16)), 12), _mm_set1_epi16(7));
        n = _mm_or_si128(w, _mm_slli_epi16(w, 8));
    } else if constexpr (F == EF_IQ2XXS) {
        int v; std::memcpy(&v, half + g8_sc(F) + s * 4, 4); const __m128i x = _mm_cvtsi32_si128(v);
        n = _mm_and_si128(_mm_unpacklo_epi8(x, _mm_srli_epi16(x, 4)), m4); n = _mm_unpacklo_epi8(n, n);
    } else { const __m128i x = _mm_loadl_epi64((const __m128i*) (half + g8_sc(F) + s * 8)); n = _mm_and_si128(_mm_unpacklo_epi8(x, _mm_srli_epi16(x, 4)), m4); }
    return _mm_add_epi8(_mm_add_epi8(n, n), _mm_set1_epi8(1));
}
// the 8 codebook numbers of block pair m, in pair order
template<int F> inline __m256i g8_numbers(const uint8_t* half, int64_t s, int m) {
    __m256i ix = _mm256_cvtepu8_epi32(_mm_shufflelo_epi16(_mm_loadl_epi64((const __m128i*) (half + s * 32 + 8 * m)), 0xD8));
    if constexpr (F == EF_IQ2S) ix = _mm256_or_si256(ix, _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(load_u16(half + g8_hi(F) + s * 8 + 2 * m)), _mm256_setr_epi32(0, 2, 8, 10, 4, 6, 12, 14)), _mm256_set1_epi32(3)), 8));
    else if constexpr (F == EF_IQ2XS) ix = _mm256_or_si256(ix, _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(half[g8_hi(F) + s * 4 + m]), _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7)), _mm256_set1_epi32(1)), 8));
    else if constexpr (F == EF_IQ1S) {
        int w; std::memcpy(&w, half + G8_SGN + s * 16 + 4 * m, 4);
        ix = _mm256_or_si256(ix, _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w), _mm256_setr_epi32(0, 3, 16, 19, 6, 9, 22, 25)), _mm256_set1_epi32(7)), 8));
    }
    return ix;
}
#endif

#if defined(__AVX512BW__)
// Convert a complete block in registers, preserving round-to-nearest and
// the same per-block scaling as the scalar CPU and GPU paths.
inline void quant_block(const float* x, int b, int8_t* q, float* d) {
    __m512 a=_mm512_loadu_ps(x), c=_mm512_loadu_ps(x+16);
    float am=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a),_mm512_abs_ps(c)));
    const __m512 inv=_mm512_set1_ps(am>0.f ? 127.f/am : 0.f);
    auto pack=[&](__m512 v) { return _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v,inv))); };
    auto* qp=q+(b>>1)*64+(b&1)*16;
    _mm_storeu_si128((__m128i*)qp,pack(a));
    _mm_storeu_si128((__m128i*)(qp+32),pack(c));
    float* dp=d+(b>>1)*16+(b&1)*4;
    __m128 sc=_mm_set1_ps(am/127.f);
    _mm_storeu_ps(dp,sc); _mm_storeu_ps(dp+8,sc);
}
inline void quant_pairs(const float* x,int n,int8_t* q,float* d) {
    for (int b=0;b<n/32;++b) quant_block(x+32*b,b,q,d);
}

// acc[k] += row . x[k] for a repacked MXFP4 row of nb blocks (nb % 2 == 0) against nt int8 pair-ordered vectors
static int g_pf = std::getenv("NC_CPU_PF") ? std::atoi(std::getenv("NC_CPU_PF")) : 1024;
template<int Rows> inline void dot_impl(const uint8_t* q, const uint8_t* sc, int nb, const int8_t* const* xq, const float* const* xd, int nt, float* acc) {
    if constexpr (Rows!=0) nt=Rows;
    const int pf = g_pf;
    if (pf > 0) _mm_prefetch((const char*) (sc + pf / 16), _MM_HINT_T0);
    const __m512i tab = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
    const __m512i eight = _mm512_set1_epi8(8), ones = _mm512_set1_epi16(1), zero = _mm512_setzero_si512();
    const __m256i m4 = _mm256_set1_epi8(15);
    __m512 a[Rows ? Rows : MAXT_CPU];
    for (int k = 0; k < nt; ++k) a[k] = _mm512_setzero_ps();
    const int np = nb / 2;
    for (int g = 0; g < np; g += 8) {
        // 16 block scales -> floats 2^(e - 128)
        const int nbg = nb - 2 * g < 16 ? nb - 2 * g : 16;
        const __m512i e = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8((__mmask16) ((1u << nbg) - 1), sc + 2 * g));
        const __m512i big = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
        const __m512i small = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
        const __m512 ws = _mm512_castsi512_ps(_mm512_mask_blend_epi32(_mm512_cmplt_epi32_mask(e, _mm512_set1_epi32(2)), big, small));
        const int pe = g + 8 < np ? g + 8 : np;
        for (int p = g; p < pe; ++p) {
            const int m = p - g;
            const __m512i pidx = _mm512_setr_epi32(2 * m, 2 * m, 2 * m, 2 * m, 2 * m + 1, 2 * m + 1, 2 * m + 1, 2 * m + 1,
                                                   2 * m, 2 * m, 2 * m, 2 * m, 2 * m + 1, 2 * m + 1, 2 * m + 1, 2 * m + 1);
            const __m512 wsp = _mm512_permutexvar_ps(pidx, ws);
            if (pf > 0 && (p & 1) == 0) _mm_prefetch((const char*) (q + (size_t) p * 32 + pf), _MM_HINT_T0);
            const __m256i q2 = _mm256_loadu_si256((const __m256i*) (q + (size_t) p * 32));
            const __m256i lo = _mm256_and_si256(q2, m4), hi = _mm256_and_si256(_mm256_srli_epi16(q2, 4), m4);
            const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            const __m512i aw = _mm512_shuffle_epi8(tab, idx);
            const __mmask64 neg = _mm512_test_epi8_mask(idx, eight);
            for (int k = 0; k < nt; ++k) {
                const __m512i xv = _mm512_loadu_si512((const void*) (xq[k] + (size_t) p * 64));
                const __m512i sx = _mm512_mask_sub_epi8(xv, neg, zero, xv);
                const __m512i d = _mm512_madd_epi16(_mm512_maddubs_epi16(aw, sx), ones);
                a[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(wsp, _mm512_loadu_ps(xd[k] + (size_t) p * 16)), a[k]);
            }
        }
    }
    for (int k = 0; k < nt; ++k) acc[k] += _mm512_reduce_add_ps(a[k]);
}

// 4-row simultaneous AVX-512 MXFP4 UP dot (NB = 24 = 12 pairs): loads activation xq/xd ONCE per 4 rows,
// 4 independent FMA chains (eliminates FMA latency stall on Skylake-X).
template <int Rows>
static inline void dot_up4_avx512(const uint8_t* base, int64_t r0, const int8_t* const* xq, const float* const* xd, int nt, float (*hv)[32], int off) {
    if constexpr (Rows != 0) nt = Rows;
    constexpr int NB = LATENT / 32;   // 24
    constexpr int NP = NB / 2;        // 12
    const __m512i tab = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
    const __m512i eight = _mm512_set1_epi8(8), ones = _mm512_set1_epi16(1), zero = _mm512_setzero_si512();
    const __m512i one32 = _mm512_set1_epi32(1), two32 = _mm512_set1_epi32(2), sub32 = _mm512_set1_epi32(0x00200000);
    const __m256i m4 = _mm256_set1_epi8(15);
    const uint8_t* qp[4];
    const uint8_t* sp[4];
    for (int rr = 0; rr < 4; ++rr) {
        qp[rr] = base + (size_t) (r0 + rr) * NB * 16;
        sp[rr] = base + MX_SC + (size_t) (r0 + rr) * NB;
    }
    const int pf = g_pf;
    if (pf > 0) {
        for (int rr = 0; rr < 4; ++rr) {
            _mm_prefetch((const char*) (qp[rr] + 4 * NB * 16), _MM_HINT_T0);
            _mm_prefetch((const char*) (sp[rr] + 4 * NB), _MM_HINT_T0);
        }
    }
    constexpr int NR = Rows ? Rows : MAXT_CPU;
    __m512 a[4][NR];
    for (int rr = 0; rr < 4; ++rr)
        for (int k = 0; k < nt; ++k) a[rr][k] = _mm512_setzero_ps();
    // 2 groups: g=0 (pairs 0..7, 16 scales) and g=8 (pairs 8..11, 8 scales)
    for (int g = 0; g < NP; g += 8) {
        const int nbg = (g == 0) ? 16 : 8;
        const __mmask16 mk = (g == 0) ? (__mmask16) 0xFFFFu : (__mmask16) 0x00FFu;
        __m512 ws[4];
        for (int rr = 0; rr < 4; ++rr) {
            const __m512i e = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(mk, sp[rr] + 2 * g));
            const __m512i big = _mm512_slli_epi32(_mm512_sub_epi32(e, one32), 23);
            const __m512i small = _mm512_sllv_epi32(sub32, e);
            ws[rr] = _mm512_castsi512_ps(_mm512_mask_blend_epi32(_mm512_cmplt_epi32_mask(e, two32), big, small));
        }
        (void) nbg;
        const int pe = g + 8 < NP ? g + 8 : NP;
        for (int p = g; p < pe; ++p) {
            const int m = p - g;
            const __m512i pidx = _mm512_setr_epi32(2 * m, 2 * m, 2 * m, 2 * m, 2 * m + 1, 2 * m + 1, 2 * m + 1, 2 * m + 1,
                                                   2 * m, 2 * m, 2 * m, 2 * m, 2 * m + 1, 2 * m + 1, 2 * m + 1, 2 * m + 1);
            __m512i xv[NR];
            __m512 xdv[NR];
            for (int k = 0; k < nt; ++k) {
                xv[k]  = _mm512_loadu_si512((const void*) (xq[k] + (size_t) p * 64));
                xdv[k] = _mm512_loadu_ps(xd[k] + (size_t) p * 16);
            }
            for (int rr = 0; rr < 4; ++rr) {
                const __m512 wsp = _mm512_permutexvar_ps(pidx, ws[rr]);
                if (pf > 0 && (p & 1) == 0) _mm_prefetch((const char*) (qp[rr] + (size_t) p * 32 + pf), _MM_HINT_T0);
                const __m256i q2 = _mm256_loadu_si256((const __m256i*) (qp[rr] + (size_t) p * 32));
                const __m256i lo = _mm256_and_si256(q2, m4), hi = _mm256_and_si256(_mm256_srli_epi16(q2, 4), m4);
                const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                const __m512i aw = _mm512_shuffle_epi8(tab, idx);
                const __mmask64 neg = _mm512_test_epi8_mask(idx, eight);
                for (int k = 0; k < nt; ++k) {
                    const __m512i sx = _mm512_mask_sub_epi8(xv[k], neg, zero, xv[k]);
                    const __m512i d = _mm512_madd_epi16(_mm512_maddubs_epi16(aw, sx), ones);
                    a[rr][k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(wsp, xdv[k]), a[rr][k]);
                }
            }
        }
    }
    for (int rr = 0; rr < 4; ++rr)
        for (int k = 0; k < nt; ++k) hv[k][off + rr] = _mm512_reduce_add_ps(a[rr][k]);
}

// 2-row simultaneous AVX-512 MXFP4 UP dot for nt >= 5 (keeps accumulators in <=16 ZMMs, loads xq/xd once per 2 rows)
static inline void dot_up2_avx512(const uint8_t* base, int64_t r0, const int8_t* const* xq, const float* const* xd, int nt, float (*hv)[32], int off) {
    constexpr int NB = LATENT / 32;
    constexpr int NP = NB / 2;
    const __m512i tab = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
    const __m512i eight = _mm512_set1_epi8(8), ones = _mm512_set1_epi16(1), zero = _mm512_setzero_si512();
    const __m512i one32 = _mm512_set1_epi32(1), two32 = _mm512_set1_epi32(2), sub32 = _mm512_set1_epi32(0x00200000);
    const __m256i m4 = _mm256_set1_epi8(15);
    const uint8_t* qp[2] = {base + (size_t) r0 * NB * 16, base + (size_t) (r0 + 1) * NB * 16};
    const uint8_t* sp[2] = {base + MX_SC + (size_t) r0 * NB, base + MX_SC + (size_t) (r0 + 1) * NB};
    const int pf = g_pf;
    if (pf > 0) {
        _mm_prefetch((const char*) (qp[0] + 2 * NB * 16), _MM_HINT_T0);
        _mm_prefetch((const char*) (qp[1] + 2 * NB * 16), _MM_HINT_T0);
    }
    __m512 a[2][MAXT_CPU];
    for (int rr = 0; rr < 2; ++rr)
        for (int k = 0; k < nt; ++k) a[rr][k] = _mm512_setzero_ps();
    for (int g = 0; g < NP; g += 8) {
        const __mmask16 mk = (g == 0) ? (__mmask16) 0xFFFFu : (__mmask16) 0x00FFu;
        __m512 ws[2];
        for (int rr = 0; rr < 2; ++rr) {
            const __m512i e = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(mk, sp[rr] + 2 * g));
            const __m512i big = _mm512_slli_epi32(_mm512_sub_epi32(e, one32), 23);
            const __m512i small = _mm512_sllv_epi32(sub32, e);
            ws[rr] = _mm512_castsi512_ps(_mm512_mask_blend_epi32(_mm512_cmplt_epi32_mask(e, two32), big, small));
        }
        const int pe = g + 8 < NP ? g + 8 : NP;
        for (int p = g; p < pe; ++p) {
            const int m = p - g;
            const __m512i pidx = _mm512_setr_epi32(2 * m, 2 * m, 2 * m, 2 * m, 2 * m + 1, 2 * m + 1, 2 * m + 1, 2 * m + 1,
                                                   2 * m, 2 * m, 2 * m, 2 * m, 2 * m + 1, 2 * m + 1, 2 * m + 1, 2 * m + 1);
            for (int rr = 0; rr < 2; ++rr) {
                const __m512 wsp = _mm512_permutexvar_ps(pidx, ws[rr]);
                const __m256i q2 = _mm256_loadu_si256((const __m256i*) (qp[rr] + (size_t) p * 32));
                const __m256i lo = _mm256_and_si256(q2, m4), hi = _mm256_and_si256(_mm256_srli_epi16(q2, 4), m4);
                const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                const __m512i aw = _mm512_shuffle_epi8(tab, idx);
                const __mmask64 neg = _mm512_test_epi8_mask(idx, eight);
                for (int k = 0; k < nt; ++k) {
                    const __m512i xv = _mm512_loadu_si512((const void*) (xq[k] + (size_t) p * 64));
                    const __m512i sx = _mm512_mask_sub_epi8(xv, neg, zero, xv);
                    const __m512i d = _mm512_madd_epi16(_mm512_maddubs_epi16(aw, sx), ones);
                    a[rr][k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(wsp, _mm512_loadu_ps(xd[k] + (size_t) p * 16)), a[rr][k]);
                }
            }
        }
    }
    for (int rr = 0; rr < 2; ++rr)
        for (int k = 0; k < nt; ++k) hv[k][off + rr] = _mm512_reduce_add_ps(a[rr][k]);
}

// Scales of one super-block's 4 block pairs as floats in pair order [b0 x4 | b1 x4 | b0 x4 | b1 x4]
inline __m256 grid_scales(const uint8_t* half, int64_t s, float k) {   // the 8 blocks' d (2 s + 1) k
    uint32_t sc; uint16_t d; std::memcpy(&sc, half + GR_SC + s * 4, 4); std::memcpy(&d, half + GR_D + s * 2, 2);
    const __m256i n = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) sc), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(n, n), _mm256_set1_epi32(1))), _mm256_set1_ps(half_f32(d) * k));
}
// the bits of two blocks (nc_experts.hpp bit_pos) as a mask over [b0 0..15 | b1 0..15 | b0 16..31 | b1 16..31]
inline __mmask64 bits2(const uint8_t* p) {
    const __m512i w = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1), _mm512_castsi128_si512(_mm_loadl_epi64((const __m128i*) p)));
    const __m512i t = _mm512_setr_epi32(0x01010101, 0x02020202, 0x04040404, 0x08080808, 0x01010101, 0x02020202, 0x04040404, 0x08080808,
                                        0x10101010, 0x20202020, 0x40404040, (int) 0x80808080, 0x10101010, 0x20202020, 0x40404040, (int) 0x80808080);
    return _mm512_test_epi8_mask(w, t);
}
// the 2-bit codes of two blocks (8 bytes each) as bytes in the same order
inline __m512i crumbs2(const uint8_t* p) {
    const __m512i w = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 0, 1, 1, 0, 0, 1, 1), _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*) p)));
    return _mm512_and_si512(_mm512_srlv_epi64(w, _mm512_setr_epi64(0, 2, 0, 2, 4, 6, 4, 6)), _mm512_set1_epi8(3));
}
inline __m512 dot_signed(__m512i aw, __mmask64 neg, __m512i x) {
    const __m512i sx = _mm512_mask_sub_epi8(x, neg, _mm512_setzero_si512(), x);
    return _mm512_cvtepi32_ps(_mm512_madd_epi16(_mm512_maddubs_epi16(aw, sx), _mm512_set1_epi16(1)));
}

template<int F, int Rows> inline void dot_grid(const uint8_t* half, int64_t b0, int nb, const int8_t* const* xq, const float* const* xd, int nt, float* acc) {
    if constexpr (Rows != 0) nt = Rows;
    const int pf = g_pf;
    const int32_t* tab = grid_bytes(F);
    __m512 a[Rows ? Rows : MAXT_CPU];
    for (int k = 0; k < nt; ++k) a[k] = _mm512_setzero_ps();
    for (int p = 0; p < nb / 2; p += 4) {
        const int64_t b = b0 + 2 * p, s = b / 8;
        const __m512 ws = _mm512_castps256_ps512(grid_scales(half, s, EXP_SCALE_K[F]));
        if (pf > 0) { _mm_prefetch((const char*) (half + s * 64 + pf), _MM_HINT_T0); _mm_prefetch((const char*) (half + GR_SGN + s * 32 + pf / 2), _MM_HINT_T0); }
        for (int m = 0; m < 4; ++m) {
            const __m512 wsp = _mm512_permutexvar_ps(_mm512_add_epi32(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1), _mm512_set1_epi32(2 * m)), ws);
            __m512i ix = _mm512_cvtepu8_epi32(_mm_shuffle_epi32(_mm_loadu_si128((const __m128i*) (half + s * 64 + m * 16)), 0xD8));
            if constexpr (F == EF_IQ3S) {
                uint16_t h; std::memcpy(&h, half + GR_HI + s * 8 + 2 * m, 2);
                ix = _mm512_mask_add_epi32(ix, (__mmask16) ((h & 0xF00F) | ((h & 0x00F0) << 4) | ((h & 0x0F00) >> 4)), ix, _mm512_set1_epi32(256));
            }
            const __m512i aw = _mm512_i32gather_epi32(ix, tab, 4);
            const __mmask64 neg = bits2(half + GR_SGN + s * 32 + m * 8);
            for (int k = 0; k < nt; ++k)
                a[k] = _mm512_fmadd_ps(dot_signed(aw, neg, _mm512_loadu_si512(xq[k] + (size_t) (p + m) * 64)), _mm512_mul_ps(wsp, _mm512_loadu_ps(xd[k] + (size_t) (p + m) * 16)), a[k]);
        }
    }
    for (int k = 0; k < nt; ++k) acc[k] += _mm512_reduce_add_ps(a[k]);
}

template<int F, int Rows> inline void dot_crumb(const uint8_t* half, int64_t b0, int nb, const int8_t* const* xq, const float* const* xd, int nt, float* acc) {
    if constexpr (Rows != 0) nt = Rows;
    const int pf = g_pf;
    const __m512i mag = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m512i idx0 = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 3, 3, 3, 3);   // half-block scales: [b0 lo, b0 hi, b1 lo, b1 hi] -> pair order
    __m512 a[Rows ? Rows : MAXT_CPU];
    for (int k = 0; k < nt; ++k) a[k] = _mm512_setzero_ps();
    for (int p = 0; p < nb / 2; p += 4) {
        const int64_t b = b0 + 2 * p, s = b / 8;
        if (pf > 0) { _mm_prefetch((const char*) (half + s * 64 + pf), _MM_HINT_T0); if (F != EF_Q2K) _mm_prefetch((const char*) (half + C3_B2 + s * 32 + pf / 2), _MM_HINT_T0); }
        __m512 sc, mn = _mm512_setzero_ps();
        if constexpr (F == EF_Q2K) {
            uint16_t d, dm; std::memcpy(&d, half + C2_D + s * 4, 2); std::memcpy(&dm, half + C2_D + s * 4 + 2, 2);
            const __m512i sm = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (half + C2_SC + s * 16)));
            sc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(sm, _mm512_set1_epi32(15))), _mm512_set1_ps(half_f32(d)));
            mn = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(sm, 4)), _mm512_set1_ps(half_f32(dm)));
        } else {
            uint16_t d; std::memcpy(&d, half + C3_D + s * 2, 2);
            sc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*) (half + C3_SC + s * 16)))), _mm512_set1_ps(half_f32(d) * EXP_SCALE_K[F]));
        }
        for (int m = 0; m < 4; ++m) {
            const __m512i idx = _mm512_add_epi32(idx0, _mm512_set1_epi32(4 * m));
            const __m512 wsp = _mm512_permutexvar_ps(idx, sc);
            __m512i aw = crumbs2(half + s * 64 + m * 16);
            __mmask64 neg = 0;
            if constexpr (F != EF_Q2K) { neg = bits2(half + C3_B2 + s * 32 + m * 8); aw = _mm512_shuffle_epi8(mag, _mm512_mask_add_epi8(aw, neg, aw, _mm512_set1_epi8(4))); }
            for (int k = 0; k < nt; ++k) {
                const __m512i xv = _mm512_loadu_si512(xq[k] + (size_t) (p + m) * 64);
                const __m512 xs = _mm512_loadu_ps(xd[k] + (size_t) (p + m) * 16);
                a[k] = _mm512_fmadd_ps(dot_signed(aw, neg, xv), _mm512_mul_ps(wsp, xs), a[k]);
                if constexpr (F == EF_Q2K) a[k] = _mm512_fnmadd_ps(dot_signed(_mm512_set1_epi8(1), 0, xv), _mm512_mul_ps(_mm512_permutexvar_ps(idx, mn), xs), a[k]);
            }
        }
    }
    for (int k = 0; k < nt; ++k) acc[k] += _mm512_reduce_add_ps(a[k]);
}
// GRID8: 8 values a codebook number.  The numbers of a pair of blocks come as [b0 0,1 | b1 0,1 | b0 2,3 | b1 2,3], the pair order.
template<int F, int Rows> inline void dot_grid8(const uint8_t* half, int64_t b0, int nb, const int8_t* const* xq, const float* const* xd, int nt, float* acc) {
    if constexpr (Rows != 0) nt = Rows;
    const int pf = g_pf / 2;
    const int64_t* tab = grid8_bytes(F);
    const __m512i idx0 = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 3, 3, 3, 3);   // half-block scales -> pair order
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(-7, 1, 9, 0, -9, -1, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    __m512 a[Rows ? Rows : MAXT_CPU];
    for (int k = 0; k < nt; ++k) a[k] = _mm512_setzero_ps();
    for (int p = 0; p < nb / 2; p += 4) {
        const int64_t b = b0 + 2 * p, s = b / 8;
        if (pf > 0) { _mm_prefetch((const char*) (half + s * 32 + pf), _MM_HINT_T0); if (F != EF_IQ1S) _mm_prefetch((const char*) (half + G8_SGN + s * 32 + pf), _MM_HINT_T0); }
        const __m512 sc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g8_scales<F>(half, s))), _mm512_set1_ps(half_f32(load_u16(half + g8_d(F) + s * 2)) * EXP_SCALE_K[F]));
        for (int m = 0; m < 4; ++m) {
            const __m512 wsp = _mm512_permutexvar_ps(_mm512_add_epi32(idx0, _mm512_set1_epi32(4 * m)), sc);
            __m512i aw = _mm512_i32gather_epi64(g8_numbers<F>(half, s, m), tab, 8);
            __mmask64 neg;
            if constexpr (F == EF_IQ1S) {   // the table holds g + 1: with the block's shift it picks a weight with its sign
                uint32_t w; std::memcpy(&w, half + G8_SGN + s * 16 + 4 * m, 4);
                const __mmask64 sh = (w & 0x8000u ? 0x0000FFFF0000FFFFull : 0) | (w >> 31 ? 0xFFFF0000FFFF0000ull : 0);
                aw = _mm512_shuffle_epi8(lut, _mm512_mask_add_epi8(aw, sh, aw, _mm512_set1_epi8(4)));
                neg = _mm512_movepi8_mask(aw); aw = _mm512_abs_epi8(aw);
            } else neg = bits2(half + G8_SGN + s * 32 + m * 8);
            for (int k = 0; k < nt; ++k)
                a[k] = _mm512_fmadd_ps(dot_signed(aw, neg, _mm512_loadu_si512(xq[k] + (size_t) (p + m) * 64)), _mm512_mul_ps(wsp, _mm512_loadu_ps(xd[k] + (size_t) (p + m) * 16)), a[k]);
        }
    }
    for (int k = 0; k < nt; ++k) acc[k] += _mm512_reduce_add_ps(a[k]);
}

// ---- codebook formats, several matrix rows at a time.  The activations are laid out once in the order in which the codes come out of the
// books, so nothing has to be interleaved per weight:
//   2 bits (8 values a number): super-block = 4 vectors; vector k, word e = values 8 (e % 4) + 2 k, + 1 of block e / 4
//   3 bits (4 values a number): super-block = 2 x 2 vectors; vector u of half h, word e = values 4 (e % 8) + 2 u, + 1 of block 4 h + e / 8
// All vectors of a super-block (half) then share their scales: the products are summed as integers and scaled once.
enum XOrder { XO_PAIR, XO_2BIT, XO_3BIT };
constexpr XOrder x_order(int f) { return fmt_grid8(f) ? XO_2BIT : f == EF_IQ3XXS || f == EF_IQ3S ? XO_3BIT : XO_PAIR; }
inline void quant_block_for(int f, const float* x, int b, int8_t* q, float* d) {
    const XOrder o = x_order(f);
    if (o == XO_PAIR) { quant_block(x, b, q, d); return; }
    const __m512 a = _mm512_loadu_ps(x), c = _mm512_loadu_ps(x + 16);
    const float am = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(c)));
    const __m512 inv = _mm512_set1_ps(am > 0.f ? 127.f / am : 0.f);
    const __m128i lo = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(a, inv))), hi = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(c, inv)));
    q += (size_t) (b >> 3) * 256;
    const __m128 sc = _mm_set1_ps(am / 127.f);
    if (o == XO_2BIT) {
        const __m128i p = _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15), l = _mm_shuffle_epi8(lo, p), h = _mm_shuffle_epi8(hi, p);
        const __m128i k01 = _mm_unpacklo_epi32(l, h), k23 = _mm_unpackhi_epi32(l, h);
        q += (b & 7) * 8;
        _mm_storel_epi64((__m128i*) q, k01); _mm_storeh_pd((double*) (q + 64), _mm_castsi128_pd(k01));
        _mm_storel_epi64((__m128i*) (q + 128), k23); _mm_storeh_pd((double*) (q + 192), _mm_castsi128_pd(k23));
        _mm_storel_pi((__m64*) (d + (b >> 3) * 16 + (b & 7) * 2), sc);
    } else {
        const __m128i p = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15), l = _mm_shuffle_epi8(lo, p), h = _mm_shuffle_epi8(hi, p);
        q += (b >> 2 & 1) * 128 + (b & 3) * 16;
        _mm_storeu_si128((__m128i*) q, _mm_unpacklo_epi64(l, h)); _mm_storeu_si128((__m128i*) (q + 64), _mm_unpackhi_epi64(l, h));
        _mm_storeu_ps(d + (b >> 3) * 32 + (b >> 2 & 1) * 16 + (b & 3) * 4, sc);
    }
}
struct BookTabs {   // 16 bits an entry.  3 bits: values 0, 2, 1, 3 as ascending nibbles; 2 bits: value 2 k in bits 2 k, value 2 k + 1 in bits 8 + 2 k
    alignas(64) uint16_t w[256 + 512 + 256 + 512 + 1024 + 2048 + 32];
    BookTabs() {
        uint16_t* o = w; std::memset(w, 0, sizeof w);
        for (int i = 0; i < 768; ++i) { const int lv = i < 256 ? GRID_IQ3XXS[i] : GRID_IQ3S[i - 256]; auto c = [&](int j) { return (lv >> (3 * j)) & 7; }; *o++ = (uint16_t) (c(0) | c(2) << 4 | c(1) << 8 | c(3) << 12); }
        auto two = [&](const uint16_t* g, int n) { for (int i = 0; i < n; ++i) { int v = 0; for (int j = 0; j < 8; ++j) v |= ((g[i] >> (2 * j)) & 3) << (j & 1 ? 8 + (j - 1) : j); *o++ = (uint16_t) v; } };
        two(GRID_IQ2XXS, 256); two(GRID_IQ2XS, 512); two(GRID_IQ2S, 1024); two(GRID_IQ1S, 2048);
    }
    const uint16_t* of(int f) const { return w + (f == EF_IQ3XXS ? 0 : f == EF_IQ3S ? 256 : f == EF_IQ2XXS ? 768 : f == EF_IQ2XS ? 1024 : f == EF_IQ2S ? 1536 : 2560); }
};
const BookTabs BOOKS;
#define NC_INL inline __attribute__((always_inline))
NC_INL __m512i book256(const uint16_t* t, __m512i ix, __mmask32 k6, __mmask32 k7) {
    const __m512i a = _mm512_permutex2var_epi16(_mm512_load_si512(t), ix, _mm512_load_si512(t + 32)), b = _mm512_permutex2var_epi16(_mm512_load_si512(t + 64), ix, _mm512_load_si512(t + 96));
    const __m512i c = _mm512_permutex2var_epi16(_mm512_load_si512(t + 128), ix, _mm512_load_si512(t + 160)), d = _mm512_permutex2var_epi16(_mm512_load_si512(t + 192), ix, _mm512_load_si512(t + 224));
    return _mm512_mask_blend_epi16(k7, _mm512_mask_blend_epi16(k6, a, b), _mm512_mask_blend_epi16(k6, c, d));
}
NC_INL __m512i book_small(const uint16_t* t, const uint8_t* num, bool big, uint32_t hi) {   // 32 numbers of a book of 256 or 512
    const __m512i ix = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) num));
    const __mmask32 k6 = _mm512_test_epi16_mask(ix, _mm512_set1_epi16(0x40)), k7 = _mm512_test_epi16_mask(ix, _mm512_set1_epi16(0x80));
    const __m512i a = book256(t, ix, k6, k7);
    return big ? _mm512_mask_blend_epi16(_cvtu32_mask32(hi), a, book256(t + 256, ix, k6, k7)) : a;
}
NC_INL __m512i book_large(const uint16_t* t, __m512i ix) {   // 32 numbers as words
    const __m512i e = _mm512_i32gather_epi32(_mm512_and_si512(ix, _mm512_set1_epi32(0xFFFF)), t, 2), o = _mm512_i32gather_epi32(_mm512_srli_epi32(ix, 16), t, 2);
    return _mm512_mask_blend_epi16(0xAAAAAAAAu, e, _mm512_slli_epi32(o, 16));
}
// out[k][i] = (row r0 + i) . x[k], rows of nb blocks (a multiple of 8)
template<int F, int Rows> void book_rows(const uint8_t* half, int64_t r0, int nr, int nb, const int8_t* const* xq, const float* const* xd, int nt, float* const* out) {
    if constexpr (Rows != 0) nt = Rows;
    const int nsb = nb / 8, pf = g_pf / 2; const uint16_t* tab = BOOKS.of(F);
    const __m512i one = _mm512_set1_epi16(1), zero = _mm512_setzero_si512();
    constexpr bool B3 = x_order(F) == XO_3BIT, S1 = F == EF_IQ1S;
    static const __m128i LV = _mm_loadu_si128((const __m128i*) EXP_LEVEL[F]);
    const __m512i lev = S1 ? _mm512_broadcast_i32x4(_mm_setr_epi8(2, 10, 18, 0, 0, 8, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0)) : _mm512_broadcast_i32x4(LV);   // IQ1_S: level + 9
    const __m512i m2 = _mm512_set1_epi16(0x0303), m4 = _mm512_set1_epi16(0x0F0F);
    const __m512i wq = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
    const __m512i ev = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 4, 5, 4, 5, 4, 5, 4, 5)), od = _mm512_broadcast_i32x4(_mm_setr_epi8(2, 3, 2, 3, 2, 3, 2, 3, 6, 7, 6, 7, 6, 7, 6, 7));
    const __m512i ba = _mm512_broadcast_i32x4(_mm_setr_epi16(0x0101, 0x0404, 0x1010, 0x4040, 0x0101, 0x0404, 0x1010, 0x4040)), bb = _mm512_slli_epi16(ba, 1);
    const __m512i u0 = _mm512_add_epi8(_mm512_broadcast_i32x4(_mm_set1_epi16(0x0100)), _mm512_setr_epi64(0, 0, 0x0404040404040404, 0x0404040404040404, 0x0808080808080808, 0x0808080808080808, 0x0C0C0C0C0C0C0C0C, 0x0C0C0C0C0C0C0C0C));
    const __m512i u1 = _mm512_add_epi8(u0, _mm512_set1_epi8(2)), be = _mm512_broadcast_i32x4(_mm_setr_epi16(0x0101, 0x0202, 0x0404, 0x0808, 0x1010, 0x2020, 0x4040, (short) 0x8080));
    alignas(64) int16_t nine[S1 ? (Rows ? Rows : MAXT_CPU) : 1][S1 ? FF_EXP / 8 : 1];   // 9 x the sums of the activations
    if constexpr (S1) for (int k = 0; k < nt; ++k) for (int c = 0; c < nsb; ++c) {
        const __m512i n9 = _mm512_set1_epi8(9); const int8_t* x = xq[k] + (size_t) c * 256;
        _mm512_store_si512(nine[k] + c * 32, _mm512_add_epi16(_mm512_add_epi16(_mm512_maddubs_epi16(n9, _mm512_loadu_si512(x)), _mm512_maddubs_epi16(n9, _mm512_loadu_si512(x + 64))),
                                                              _mm512_add_epi16(_mm512_maddubs_epi16(n9, _mm512_loadu_si512(x + 128)), _mm512_maddubs_epi16(n9, _mm512_loadu_si512(x + 192)))));
    }
    const int64_t doff = B3 ? GR_D : g8_d(F);
    alignas(64) float ds[(FF_EXP / 256 + 15) & ~15];
    for (int i = 0; i < nr; ++i) {
        const int64_t s0 = (r0 + i) * nsb;
        for (int c = 0; c < nsb; c += 16) _mm512_store_ps(ds + c, _mm512_mul_ps(_mm512_cvtph_ps(_mm256_maskz_loadu_epi16((__mmask16) (nsb - c >= 16 ? 0xFFFF : (1 << (nsb - c)) - 1), half + doff + (s0 + c) * 2)), _mm512_set1_ps(EXP_SCALE_K[F])));
        __m512 a[Rows ? Rows : MAXT_CPU];
        for (int k = 0; k < nt; ++k) a[k] = _mm512_setzero_ps();
        for (int c = 0; c < nsb; ++c) {
            const int64_t s = s0 + c;
            if constexpr (B3) {
                if (pf > 0) { _mm_prefetch((const char*) (half + s * 64 + 2 * pf), _MM_HINT_T0); _mm_prefetch((const char*) (half + GR_SGN + s * 32 + pf), _MM_HINT_T0); }
                uint32_t sc4; std::memcpy(&sc4, half + GR_SC + s * 4, 4);
                const __m256i n = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) sc4), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
                const __m512 sc = _mm512_castps256_ps512(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(n, n), _mm256_set1_epi32(1))), _mm256_broadcast_ss(ds + c)));
                uint64_t hb = 0; if constexpr (F == EF_IQ3S) std::memcpy(&hb, half + GR_HI + s * 8, 8);
                for (int h = 0; h < 2; ++h) {
                    const __m512i w = book_small(tab, half + s * 64 + 32 * h, F == EF_IQ3S, (uint32_t) (hb >> (32 * h)));
                    const __m512i g0 = _mm512_shuffle_epi8(lev, _mm512_and_si512(w, m4)), g1 = _mm512_shuffle_epi8(lev, _mm512_and_si512(_mm512_srli_epi16(w, 4), m4));
                    const __m512i sg = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) (half + GR_SGN + s * 32 + 16 * h)));
                    const __mmask64 n0 = _mm512_test_epi8_mask(_mm512_shuffle_epi8(sg, u0), be), n1 = _mm512_test_epi8_mask(_mm512_shuffle_epi8(sg, u1), be);
                    const __m512 sv = _mm512_permutexvar_ps(_mm512_add_epi32(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), _mm512_set1_epi32(4 * h)), sc);
                    for (int k = 0; k < nt; ++k) {
                        const int8_t* x = xq[k] + (size_t) c * 256 + 128 * h; const __m512i x0 = _mm512_loadu_si512(x), x1 = _mm512_loadu_si512(x + 64);
                        const __m512i p = _mm512_add_epi16(_mm512_maddubs_epi16(g0, _mm512_mask_sub_epi8(x0, n0, zero, x0)), _mm512_maddubs_epi16(g1, _mm512_mask_sub_epi8(x1, n1, zero, x1)));   // 2 x 2 x 62 x 127 < 2^15
                        a[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(p, one)), _mm512_mul_ps(sv, _mm512_loadu_ps(xd[k] + (size_t) c * 32 + 16 * h)), a[k]);
                    }
                }
            } else {
                if (pf > 0) { _mm_prefetch((const char*) (half + s * 32 + pf), _MM_HINT_T0); if (!S1) _mm_prefetch((const char*) (half + G8_SGN + s * 32 + pf), _MM_HINT_T0); else _mm_prefetch((const char*) (half + G8_SGN + s * 16 + pf / 2), _MM_HINT_T0); }
                const __m512 sv = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g8_scales<F>(half, s))), _mm512_set1_ps(ds[c]));
                __m512i w, sh = zero;
                if constexpr (F == EF_IQ2XXS) w = book_small(tab, half + s * 32, false, 0);
                else if constexpr (F == EF_IQ2XS) { uint32_t hi; std::memcpy(&hi, half + g8_hi(F) + s * 4, 4); w = book_small(tab, half + s * 32, true, hi); }
                else if constexpr (F == EF_IQ2S) {
                    const __m512i rep = _mm512_setr_epi64(0x0100010001000100, 0x0100010001000100, 0x0302030203020302, 0x0302030203020302, 0x0504050405040504, 0x0504050405040504, 0x0706070607060706, 0x0706070607060706);
                    const __m512i hw = _mm512_shuffle_epi8(_mm512_broadcastq_epi64(_mm_loadl_epi64((const __m128i*) (half + g8_hi(F) + s * 8))), rep);
                    const __m512i hi = _mm512_and_si512(_mm512_srlv_epi16(hw, _mm512_broadcast_i32x4(_mm_setr_epi16(0, 2, 4, 6, 8, 10, 12, 14))), _mm512_set1_epi16(3));
                    w = book_large(tab, _mm512_or_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (half + s * 32))), _mm512_slli_epi16(hi, 8)));
                } else {
                    const __m512i rep = _mm512_setr_epi64(0x0100010001000100, 0x0302030203020302, 0x0504050405040504, 0x0706070607060706, 0x0908090809080908, 0x0B0A0B0A0B0A0B0A, 0x0D0C0D0C0D0C0D0C, 0x0F0E0F0E0F0E0F0E);
                    const __m512i hw = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) (half + G8_SGN + s * 16))), rep);
                    const __m512i hi = _mm512_and_si512(_mm512_srlv_epi16(hw, _mm512_broadcast_i32x4(_mm_setr_epi16(0, 3, 6, 9, 0, 3, 6, 9))), _mm512_set1_epi16(7));
                    w = book_large(tab, _mm512_or_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (half + s * 32))), _mm512_slli_epi16(hi, 8)));
                    sh = _mm512_and_si512(_mm512_srai_epi16(hw, 15), _mm512_set1_epi8(4));   // the block's shift picks the other half of the levels
                }
                __m512i g0 = _mm512_and_si512(w, m2), g1 = _mm512_and_si512(_mm512_srli_epi16(w, 2), m2), g2 = _mm512_and_si512(_mm512_srli_epi16(w, 4), m2), g3 = _mm512_and_si512(_mm512_srli_epi16(w, 6), m2);
                if constexpr (S1) {
                    g0 = _mm512_shuffle_epi8(lev, _mm512_or_si512(g0, sh)); g1 = _mm512_shuffle_epi8(lev, _mm512_or_si512(g1, sh)); g2 = _mm512_shuffle_epi8(lev, _mm512_or_si512(g2, sh)); g3 = _mm512_shuffle_epi8(lev, _mm512_or_si512(g3, sh));
                    for (int k = 0; k < nt; ++k) {
                        const int8_t* x = xq[k] + (size_t) c * 256;
                        const __m512i p = _mm512_add_epi16(_mm512_add_epi16(_mm512_maddubs_epi16(g0, _mm512_loadu_si512(x)), _mm512_maddubs_epi16(g1, _mm512_loadu_si512(x + 64))),
                                                           _mm512_add_epi16(_mm512_maddubs_epi16(g2, _mm512_loadu_si512(x + 128)), _mm512_maddubs_epi16(g3, _mm512_loadu_si512(x + 192))));   // 4 x 2 x 18 x 127 < 2^15
                        a[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(_mm512_sub_epi16(p, _mm512_load_si512(nine[k] + c * 32)), one)), _mm512_mul_ps(sv, _mm512_loadu_ps(xd[k] + (size_t) c * 16)), a[k]);
                    }
                } else {
                    g0 = _mm512_shuffle_epi8(lev, g0); g1 = _mm512_shuffle_epi8(lev, g1); g2 = _mm512_shuffle_epi8(lev, g2); g3 = _mm512_shuffle_epi8(lev, g3);
                    const __m512i z = _mm512_permutexvar_epi64(wq, _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) (half + G8_SGN + s * 32)))), ze = _mm512_shuffle_epi8(z, ev), zo = _mm512_shuffle_epi8(z, od);
                    const __mmask64 n0 = _mm512_test_epi8_mask(ze, ba), n1 = _mm512_test_epi8_mask(zo, ba), n2 = _mm512_test_epi8_mask(ze, bb), n3 = _mm512_test_epi8_mask(zo, bb);
                    for (int k = 0; k < nt; ++k) {
                        const int8_t* x = xq[k] + (size_t) c * 256;
                        const __m512i x0 = _mm512_loadu_si512(x), x1 = _mm512_loadu_si512(x + 64), x2 = _mm512_loadu_si512(x + 128), x3 = _mm512_loadu_si512(x + 192);
                        const __m512i p = _mm512_add_epi16(_mm512_maddubs_epi16(g0, _mm512_mask_sub_epi8(x0, n0, zero, x0)), _mm512_maddubs_epi16(g1, _mm512_mask_sub_epi8(x1, n1, zero, x1)));   // 2 x 2 x 43 x 127 < 2^15
                        const __m512i r = _mm512_add_epi16(_mm512_maddubs_epi16(g2, _mm512_mask_sub_epi8(x2, n2, zero, x2)), _mm512_maddubs_epi16(g3, _mm512_mask_sub_epi8(x3, n3, zero, x3)));
                        a[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_madd_epi16(p, one), _mm512_madd_epi16(r, one))), _mm512_mul_ps(sv, _mm512_loadu_ps(xd[k] + (size_t) c * 16)), a[k]);
                    }
                }
            }
        }
        for (int k = 0; k < nt; ++k) out[k][i] = _mm512_reduce_add_ps(a[k]);
    }
}
template<int F> inline void book_rows_n(const uint8_t* half, int64_t r0, int nr, int nb, const int8_t* const* x, const float* const* d, int n, float* const* out) {
    if (n == 1) book_rows<F, 1>(half, r0, nr, nb, x, d, n, out);
    else if (n == 2) book_rows<F, 2>(half, r0, nr, nb, x, d, n, out);
    else book_rows<F, 0>(half, r0, nr, nb, x, d, n, out);
}
inline void book_rows_i8(int f, const uint8_t* half, int64_t r0, int nr, int nb, const int8_t* const* x, const float* const* d, int n, float* const* out) {
    switch (f) {
        case EF_IQ3XXS: book_rows_n<EF_IQ3XXS>(half, r0, nr, nb, x, d, n, out); return;
        case EF_IQ3S: book_rows_n<EF_IQ3S>(half, r0, nr, nb, x, d, n, out); return;
        case EF_IQ2S: book_rows_n<EF_IQ2S>(half, r0, nr, nb, x, d, n, out); return;
        case EF_IQ2XS: book_rows_n<EF_IQ2XS>(half, r0, nr, nb, x, d, n, out); return;
        case EF_IQ2XXS: book_rows_n<EF_IQ2XXS>(half, r0, nr, nb, x, d, n, out); return;
        default: book_rows_n<EF_IQ1S>(half, r0, nr, nb, x, d, n, out);
    }
}
#elif defined(NC_I8_AVX2)
inline float hmax8(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
}
inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
// The same block quantization as the AVX-512 path: scale 127 / max|x|, round to nearest even, pair order.
inline void quant_block(const float* x, int b, int8_t* q, float* d) {
    const __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8), v2 = _mm256_loadu_ps(x + 16), v3 = _mm256_loadu_ps(x + 24);
    const __m256 sg = _mm256_set1_ps(-0.0f);
    const float am = hmax8(_mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sg, v0), _mm256_andnot_ps(sg, v1)),
                                         _mm256_max_ps(_mm256_andnot_ps(sg, v2), _mm256_andnot_ps(sg, v3))));
    const __m256 inv = _mm256_set1_ps(am > 0.f ? 127.f / am : 0.f);
    const __m256i i01 = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv)), _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv)));
    const __m256i i23 = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, inv)), _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv)));
    // packs works per 128-bit lane: groups of 4 come out as x0 x8 x16 x24 | x4 x12 x20 x28; put them back in order
    const __m256i i8v = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(i01, i23), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    int8_t* qp = q + (b >> 1) * 64 + (b & 1) * 16;
    _mm_storeu_si128((__m128i*) qp, _mm256_castsi256_si128(i8v));
    _mm_storeu_si128((__m128i*) (qp + 32), _mm256_extracti128_si256(i8v, 1));
    float* dp = d + (b >> 1) * 16 + (b & 1) * 4;
    const __m128 sc = _mm_set1_ps(am / 127.f);
    _mm_storeu_ps(dp, sc); _mm_storeu_ps(dp + 8, sc);
}
inline void quant_pairs(const float* x, int n, int8_t* q, float* d) {
    for (int b = 0; b < n / 32; ++b) quant_block(x + 32 * b, b, q, d);
}
inline void quant_block_for(int, const float* x, int b, int8_t* q, float* d) { quant_block(x, b, q, d); }
// 32 activations that are never negative (ReLU^2), in order, as 0..127 and their scale; returns the mask of the ones that are not zero
inline uint32_t quant_pos_block(const float* x, int8_t* q, float* d) {
    const __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8), v2 = _mm256_loadu_ps(x + 16), v3 = _mm256_loadu_ps(x + 24);
    const float am = hmax8(_mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3)));
    *d = am / 127.f;
    if (!(am > 0.f)) { _mm256_storeu_si256((__m256i*) q, _mm256_setzero_si256()); return 0; }
    const __m256 inv = _mm256_set1_ps(127.f / am);
    const __m256i i01 = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv)), _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv)));
    const __m256i i23 = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, inv)), _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv)));
    const __m256i i8v = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(i01, i23), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256((__m256i*) q, i8v);
    return ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(i8v, _mm256_setzero_si256()));
}
// MX4C-256 down half, rows rt * 256 + 64 * [q0, q1): only the columns whose activation is not zero are read.  Two columns at a time go through
// maddubs (activation 0..127 x code -12..12), so ten pairs fit in 16 bits; each 128-bit lane then holds 8 neighbouring rows, which meet their scales.
template<int Rows> inline void mx4c_down_avx2(const uint8_t* dn, int rt, int q0, int q1, const uint32_t* nz, const int8_t* const* hq, const float* const* hd,
                                              const float* wt, int nt, float* const* out) {
    if constexpr (Rows != 0) nt = Rows;
    constexpr int NR = Rows ? Rows : MAXT_CPU, NB = FF_EXP / 32;
    const __m256i tab = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                         0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i m4 = _mm256_set1_epi8(15), one8 = _mm256_set1_epi8(1), zero = _mm256_setzero_si256();
    __m256 a[NR][2][8];
    for (int k = 0; k < nt; ++k) for (int s = 0; s < q1 - q0; ++s) for (int v = 0; v < 8; ++v) a[k][s][v] = _mm256_setzero_ps();
    for (int b = 0; b < NB; ++b) {
        uint32_t mask = nz[b];
        if (!mask) continue;
        const size_t tile = (size_t) b * 3 + (size_t) rt;
        const uint8_t* tb = dn + tile * (32 * 128);
        const uint8_t* sp = dn + MX_SC + tile * 256;
        int np = 0; int col[16][2]; bool odd = false;
        while (mask) {
            col[np][0] = __builtin_ctz(mask); mask &= mask - 1;
            if (mask) { col[np][1] = __builtin_ctz(mask); mask &= mask - 1; } else { col[np][1] = col[np][0]; odd = true; }
            ++np;
        }
        int16_t hp[NR][16];   // the two activations of a pair, one per byte (the second is 0 when the last column has no partner)
        for (int k = 0; k < nt; ++k) {
            const uint8_t* h = (const uint8_t*) hq[k] + b * 32;
            for (int p = 0; p < np; ++p) hp[k][p] = (int16_t) (h[col[p][0]] | (p == np - 1 && odd ? 0 : h[col[p][1]] << 8));
        }
        for (int s = 0; s < q1 - q0; ++s) {
            const uint8_t* cb = tb + (size_t) (q0 + s) * 32;
            __m256i i16[NR][2][4];
            const int ng = np > 10 ? 2 : 1;
            for (int g = 0, p = 0; g < ng; ++g) {
                const int pe = std::min(np, (g + 1) * 10);
                for (int k = 0; k < nt; ++k) for (int v = 0; v < 4; ++v) i16[k][g][v] = zero;
                for (; p < pe; ++p) {
                    const __m256i c0 = _mm256_loadu_si256((const __m256i*) (cb + (size_t) col[p][0] * 128)), c1 = _mm256_loadu_si256((const __m256i*) (cb + (size_t) col[p][1] * 128));
                    if (p + 2 < np) { _mm_prefetch((const char*) (cb + (size_t) col[p + 2][0] * 128), _MM_HINT_T0); _mm_prefetch((const char*) (cb + (size_t) col[p + 2][1] * 128), _MM_HINT_T0); }
                    const __m256i l0 = _mm256_shuffle_epi8(tab, _mm256_and_si256(c0, m4)), h0 = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(c0, 4), m4));
                    const __m256i l1 = _mm256_shuffle_epi8(tab, _mm256_and_si256(c1, m4)), h1 = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(c1, 4), m4));
                    const __m256i e0 = _mm256_unpacklo_epi8(l0, l1), e1 = _mm256_unpackhi_epi8(l0, l1), o0 = _mm256_unpacklo_epi8(h0, h1), o1 = _mm256_unpackhi_epi8(h0, h1);
                    for (int k = 0; k < nt; ++k) {
                        const __m256i hv = _mm256_set1_epi16(hp[k][p]);
                        __m256i* r = i16[k][g];
                        r[0] = _mm256_add_epi16(r[0], _mm256_maddubs_epi16(hv, e0)); r[1] = _mm256_add_epi16(r[1], _mm256_maddubs_epi16(hv, e1));
                        r[2] = _mm256_add_epi16(r[2], _mm256_maddubs_epi16(hv, o0)); r[3] = _mm256_add_epi16(r[3], _mm256_maddubs_epi16(hv, o1));
                    }
                }
            }
            // scales 2^(e - 128) of the 64 rows; e = 0 and 1 are below the smallest normal float and count as 0
            const uint8_t* se = sp + (size_t) (q0 + s) * 64;
            alignas(32) uint8_t em[64];
            _mm256_store_si256((__m256i*) em, _mm256_subs_epu8(_mm256_loadu_si256((const __m256i*) se), one8));
            _mm256_store_si256((__m256i*) (em + 32), _mm256_subs_epu8(_mm256_loadu_si256((const __m256i*) (se + 32)), one8));
            __m256 ws[8];
            for (int v = 0; v < 8; ++v) ws[v] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (em + 8 * v))), 23));
            for (int k = 0; k < nt; ++k) {
                const __m256 hs = _mm256_broadcast_ss(hd[k] + b);
                for (int half = 0; half < 2; ++half) {   // rows 0-15 and 32-47 from the first half of the columns' bytes, 16-31 and 48-63 from the second
                    __m256i r[2][2];
                    for (int g = 0; g < ng; ++g) { r[g][0] = _mm256_unpacklo_epi16(i16[k][g][half], i16[k][g][2 + half]); r[g][1] = _mm256_unpackhi_epi16(i16[k][g][half], i16[k][g][2 + half]); }
                    for (int u = 0; u < 2; ++u) {
                        __m256i lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(r[0][u])), hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(r[0][u], 1));
                        if (ng == 2) { lo = _mm256_add_epi32(lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(r[1][u]))); hi = _mm256_add_epi32(hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(r[1][u], 1))); }
                        const int v = half * 2 + u;
                        a[k][s][v]     = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(lo), hs), ws[v], a[k][s][v]);
                        a[k][s][v + 4] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(hi), hs), ws[v + 4], a[k][s][v + 4]);
                    }
                }
            }
        }
    }
    for (int k = 0; k < nt; ++k) {
        const __m256 w = _mm256_set1_ps(wt[k]);
        for (int s = 0; s < q1 - q0; ++s) for (int v = 0; v < 8; ++v) {
            float* o = out[k] + s * 64 + v * 8;
            _mm256_storeu_ps(o, _mm256_fmadd_ps(a[k][s][v], w, _mm256_loadu_ps(o)));
        }
    }
}

static int g_pf = std::getenv("NC_CPU_PF") ? std::atoi(std::getenv("NC_CPU_PF")) : 1024;
// acc[k] += row . x[k]: per pair of blocks, the low nibbles meet the first 32 activation bytes ([b0 0..15 | b1 0..15]) and
// the high nibbles the next 32 ([b0 16..31 | b1 16..31]); both land in lanes [b0 x4 | b1 x4], so they share one scale vector.
template<int Rows> inline void dot_impl(const uint8_t* q, const uint8_t* sc, int nb, const int8_t* const* xq, const float* const* xd, int nt, float* acc) {
    if constexpr (Rows != 0) nt = Rows;
    const int pf = g_pf;
    if (pf > 0) _mm_prefetch((const char*) (sc + pf / 16), _MM_HINT_T0);
    const __m256i tab = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                         0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i m4 = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
    __m256 a[Rows ? Rows : MAXT_CPU];
    for (int k = 0; k < nt; ++k) a[k] = _mm256_setzero_ps();
    const int np = nb / 2;
    alignas(32) float ws[8];
    for (int g = 0; g < np; g += 4) {
        // 8 block scales -> floats 2^(e - 128)
        const int nbg = nb - 2 * g < 8 ? nb - 2 * g : 8;
        if (nbg == 8) {
            const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (sc + 2 * g)));
            const __m256i big = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
            const __m256i small = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
            const __m256i lt2 = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
            _mm256_store_ps(ws, _mm256_castsi256_ps(_mm256_blendv_epi8(big, small, lt2)));
        } else {
            for (int i = 0; i < nbg; ++i) ws[i] = e8m0_half(sc[2 * g + i]);
        }
        const int pe = g + 4 < np ? g + 4 : np;
        for (int p = g; p < pe; ++p) {
            const int m = p - g;
            const __m256 wsp = _mm256_set_m128(_mm_set1_ps(ws[2 * m + 1]), _mm_set1_ps(ws[2 * m]));
            if (pf > 0 && (p & 1) == 0) _mm_prefetch((const char*) (q + (size_t) p * 32 + pf), _MM_HINT_T0);
            const __m256i q2 = _mm256_loadu_si256((const __m256i*) (q + (size_t) p * 32));
            const __m256i wl = _mm256_shuffle_epi8(tab, _mm256_and_si256(q2, m4));
            const __m256i wh = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(q2, 4), m4));
            const __m256i al = _mm256_sign_epi8(wl, wl), ah = _mm256_sign_epi8(wh, wh);
            for (int k = 0; k < nt; ++k) {
                const int8_t* xp = xq[k] + (size_t) p * 64;
                const __m256i dl = _mm256_madd_epi16(_mm256_maddubs_epi16(al, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) xp), wl)), ones);
                const __m256i dh = _mm256_madd_epi16(_mm256_maddubs_epi16(ah, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (xp + 32)), wh)), ones);
                a[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(dl, dh)), _mm256_mul_ps(wsp, _mm256_loadu_ps(xd[k] + (size_t) p * 16)), a[k]);
            }
        }
    }
    for (int k = 0; k < nt; ++k) acc[k] += hsum8(a[k]);
}

inline __m256 grid_scales(const uint8_t* half, int64_t s, float k) {   // the 8 blocks' d (2 s + 1) k
    uint32_t sc; uint16_t d; std::memcpy(&sc, half + GR_SC + s * 4, 4); std::memcpy(&d, half + GR_D + s * 2, 2);
    const __m256i n = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) sc), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(n, n), _mm256_set1_epi32(1))), _mm256_set1_ps(half_f32(d) * k));
}
// the bits of two blocks (nc_experts.hpp bit_pos) as 0xFF bytes: lo = [b0 0..15 | b1 0..15], hi = [b0 16..31 | b1 16..31]
inline void bits2(const uint8_t* p, __m256i& lo, __m256i& hi) {
    const __m256i w = _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(_mm_loadl_epi64((const __m128i*) p)), _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1));
    const __m256i tl = _mm256_setr_epi32(0x01010101, 0x02020202, 0x04040404, 0x08080808, 0x01010101, 0x02020202, 0x04040404, 0x08080808), th = _mm256_slli_epi16(tl, 4);
    lo = _mm256_cmpeq_epi8(_mm256_and_si256(w, tl), tl); hi = _mm256_cmpeq_epi8(_mm256_and_si256(w, th), th);
}
inline void crumbs2(const uint8_t* p, __m256i& lo, __m256i& hi) {
    const __m256i w = _mm256_permute4x64_epi64(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) p)), 0x50), m3 = _mm256_set1_epi8(3);
    lo = _mm256_and_si256(_mm256_srlv_epi64(w, _mm256_setr_epi64x(0, 2, 0, 2)), m3); hi = _mm256_and_si256(_mm256_srlv_epi64(w, _mm256_setr_epi64x(4, 6, 4, 6)), m3);
}
// 32 unsigned weights times 32 int8 activations, negated where neg is 0xFF
inline __m256i dot_signed(__m256i aw, __m256i neg, __m256i x) {
    const __m256i sx = _mm256_sub_epi8(_mm256_xor_si256(x, neg), neg);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), _mm256_set1_epi16(1));
}
inline __m256 lanes(__m128 a, __m128 b) { return _mm256_set_m128(b, a); }

template<int F, int Rows> inline void dot_grid(const uint8_t* half, int64_t b0, int nb, const int8_t* const* xq, const float* const* xd, int nt, float* acc) {
    if constexpr (Rows != 0) nt = Rows;
    const int pf = g_pf;
    const int32_t* tab = grid_bytes(F);
    __m256 a[Rows ? Rows : MAXT_CPU];
    for (int k = 0; k < nt; ++k) a[k] = _mm256_setzero_ps();
    for (int p = 0; p < nb / 2; p += 4) {
        const int64_t b = b0 + 2 * p, s = b / 8;
        alignas(32) float ws[8]; _mm256_store_ps(ws, grid_scales(half, s, EXP_SCALE_K[F]));
        if (pf > 0) { _mm_prefetch((const char*) (half + s * 64 + pf), _MM_HINT_T0); _mm_prefetch((const char*) (half + GR_SGN + s * 32 + pf / 2), _MM_HINT_T0); }
        for (int m = 0; m < 4; ++m) {
            const __m256 wsp = lanes(_mm_set1_ps(ws[2 * m]), _mm_set1_ps(ws[2 * m + 1]));
            // 16 codebook numbers as 16-bit lanes, then their 64 magnitudes
            __m256i ix = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) (half + s * 64 + m * 16)));
            if constexpr (F == EF_IQ3S) {
                const __m256i bit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128);
                const __m256i h = _mm256_set_m128i(_mm_set1_epi16(half[GR_HI + s * 8 + 2 * m + 1]), _mm_set1_epi16(half[GR_HI + s * 8 + 2 * m]));
                ix = _mm256_or_si256(ix, _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(h, bit), bit), _mm256_set1_epi16(256)));
            }
            const __m256i zr = _mm256_setzero_si256();
            const __m256i al = _mm256_i32gather_epi32(tab, _mm256_unpacklo_epi16(ix, zr), 4), ah = _mm256_i32gather_epi32(tab, _mm256_unpackhi_epi16(ix, zr), 4);
            __m256i nl, nh; bits2(half + GR_SGN + s * 32 + m * 8, nl, nh);
            for (int k = 0; k < nt; ++k) {
                const int8_t* xp = xq[k] + (size_t) (p + m) * 64;
                const __m256i d = _mm256_add_epi32(dot_signed(al, nl, _mm256_loadu_si256((const __m256i*) xp)), dot_signed(ah, nh, _mm256_loadu_si256((const __m256i*) (xp + 32))));
                a[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_mul_ps(wsp, _mm256_loadu_ps(xd[k] + (size_t) (p + m) * 16)), a[k]);
            }
        }
    }
    for (int k = 0; k < nt; ++k) acc[k] += hsum8(a[k]);
}

template<int F, int Rows> inline void dot_crumb(const uint8_t* half, int64_t b0, int nb, const int8_t* const* xq, const float* const* xd, int nt, float* acc) {
    if constexpr (Rows != 0) nt = Rows;
    const int pf = g_pf;
    const __m256i mag = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0));
    __m256 a[Rows ? Rows : MAXT_CPU];
    for (int k = 0; k < nt; ++k) a[k] = _mm256_setzero_ps();
    const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi8(1), four = _mm256_set1_epi8(4);
    for (int p = 0; p < nb / 2; p += 4) {
        const int64_t b = b0 + 2 * p, s = b / 8;
        if (pf > 0) { _mm_prefetch((const char*) (half + s * 64 + pf), _MM_HINT_T0); if (F != EF_Q2K) _mm_prefetch((const char*) (half + C3_B2 + s * 32 + pf / 2), _MM_HINT_T0); }
        float sc[16], mn[16];
        if constexpr (F == EF_Q2K) {
            uint16_t d, dm; std::memcpy(&d, half + C2_D + s * 4, 2); std::memcpy(&dm, half + C2_D + s * 4 + 2, 2);
            const float df = half_f32(d), mf = half_f32(dm);
            for (int i = 0; i < 16; ++i) { const uint8_t sm = half[C2_SC + s * 16 + i]; sc[i] = df * (float) (sm & 15); mn[i] = mf * (float) (sm >> 4); }
        } else {
            uint16_t d; std::memcpy(&d, half + C3_D + s * 2, 2);
            const float df = half_f32(d) * EXP_SCALE_K[F];
            for (int i = 0; i < 16; ++i) sc[i] = df * (float) (int8_t) half[C3_SC + s * 16 + i];
        }
        for (int m = 0; m < 4; ++m) {
            const __m256 sl = lanes(_mm_set1_ps(sc[4 * m]), _mm_set1_ps(sc[4 * m + 2])), sh = lanes(_mm_set1_ps(sc[4 * m + 1]), _mm_set1_ps(sc[4 * m + 3]));
            __m256i al, ah, nl = zero, nh = zero; crumbs2(half + s * 64 + m * 16, al, ah);
            if constexpr (F != EF_Q2K) {
                bits2(half + C3_B2 + s * 32 + m * 8, nl, nh);
                al = _mm256_shuffle_epi8(mag, _mm256_or_si256(al, _mm256_and_si256(nl, four))); ah = _mm256_shuffle_epi8(mag, _mm256_or_si256(ah, _mm256_and_si256(nh, four)));
            }
            for (int k = 0; k < nt; ++k) {
                const int8_t* xp = xq[k] + (size_t) (p + m) * 64;
                const __m256i x0 = _mm256_loadu_si256((const __m256i*) xp), x1 = _mm256_loadu_si256((const __m256i*) (xp + 32));
                const __m256 xs = _mm256_loadu_ps(xd[k] + (size_t) (p + m) * 16);
                __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(dot_signed(al, nl, x0)), sl);
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_signed(ah, nh, x1)), sh, v);
                if constexpr (F == EF_Q2K) {
                    const __m256 ml = lanes(_mm_set1_ps(mn[4 * m]), _mm_set1_ps(mn[4 * m + 2])), mh = lanes(_mm_set1_ps(mn[4 * m + 1]), _mm_set1_ps(mn[4 * m + 3]));
                    v = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(dot_signed(one, zero, x0)), ml, v);
                    v = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(dot_signed(one, zero, x1)), mh, v);
                }
                a[k] = _mm256_fmadd_ps(v, xs, a[k]);
            }
        }
    }
    for (int k = 0; k < nt; ++k) acc[k] += hsum8(a[k]);
}
// GRID8: 8 values a codebook number.  The numbers of a pair of blocks come as [b0 0,1 | b1 0,1 | b0 2,3 | b1 2,3], the pair order.
template<int F, int Rows> inline void dot_grid8(const uint8_t* half, int64_t b0, int nb, const int8_t* const* xq, const float* const* xd, int nt, float* acc) {
    if constexpr (Rows != 0) nt = Rows;
    const int pf = g_pf / 2;
    const long long* tab = (const long long*) grid8_bytes(F);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-7, 1, 9, 0, -9, -1, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    __m256 a[Rows ? Rows : MAXT_CPU];
    for (int k = 0; k < nt; ++k) a[k] = _mm256_setzero_ps();
    for (int p = 0; p < nb / 2; p += 4) {
        const int64_t b = b0 + 2 * p, s = b / 8;
        if (pf > 0) { _mm_prefetch((const char*) (half + s * 32 + pf), _MM_HINT_T0); if (F != EF_IQ1S) _mm_prefetch((const char*) (half + G8_SGN + s * 32 + pf), _MM_HINT_T0); }
        alignas(32) float sc[16];
        const __m128i s8 = g8_scales<F>(half, s); const __m256 d = _mm256_set1_ps(half_f32(load_u16(half + g8_d(F) + s * 2)) * EXP_SCALE_K[F]);
        _mm256_store_ps(sc, _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(s8)))); _mm256_store_ps(sc + 8, _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(s8, 8)))));
        for (int m = 0; m < 4; ++m) {
            const __m256 sl = lanes(_mm_set1_ps(sc[4 * m]), _mm_set1_ps(sc[4 * m + 2])), sh = lanes(_mm_set1_ps(sc[4 * m + 1]), _mm_set1_ps(sc[4 * m + 3]));
            const __m256i ix = g8_numbers<F>(half, s, m);
            __m256i al = _mm256_i32gather_epi64(tab, _mm256_castsi256_si128(ix), 8), ah = _mm256_i32gather_epi64(tab, _mm256_extracti128_si256(ix, 1), 8), nl, nh;
            if constexpr (F == EF_IQ1S) {   // the table holds g + 1: with the block's shift it picks a weight with its sign
                const __m256i sf = _mm256_set_m128i(_mm_set1_epi8(half[G8_SGN + s * 16 + 4 * m + 3] >> 7 << 2), _mm_set1_epi8(half[G8_SGN + s * 16 + 4 * m + 1] >> 7 << 2));
                al = _mm256_shuffle_epi8(lut, _mm256_or_si256(al, sf)); ah = _mm256_shuffle_epi8(lut, _mm256_or_si256(ah, sf));
                nl = _mm256_cmpgt_epi8(_mm256_setzero_si256(), al); nh = _mm256_cmpgt_epi8(_mm256_setzero_si256(), ah);
                al = _mm256_abs_epi8(al); ah = _mm256_abs_epi8(ah);
            } else bits2(half + G8_SGN + s * 32 + m * 8, nl, nh);
            for (int k = 0; k < nt; ++k) {
                const int8_t* xp = xq[k] + (size_t) (p + m) * 64;
                __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(dot_signed(al, nl, _mm256_loadu_si256((const __m256i*) xp))), sl);
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_signed(ah, nh, _mm256_loadu_si256((const __m256i*) (xp + 32)))), sh, v);
                a[k] = _mm256_fmadd_ps(v, _mm256_loadu_ps(xd[k] + (size_t) (p + m) * 16), a[k]);
            }
        }
    }
    for (int k = 0; k < nt; ++k) acc[k] += hsum8(a[k]);
}
#endif
#if defined(NC_I8)
template<int Rows> inline void row_dot_fmt(int f, const uint8_t* half, int64_t r, int nb, const int8_t* const* x, const float* const* d, int n, float* acc) {
    const int64_t b0 = r * nb;
    switch (f) {
        case EF_MXFP4: dot_impl<Rows>(half + b0 * 16, half + MX_SC + b0, nb, x, d, n, acc); return;
        case EF_IQ3XXS: dot_grid<EF_IQ3XXS, Rows>(half, b0, nb, x, d, n, acc); return;
        case EF_IQ3S: dot_grid<EF_IQ3S, Rows>(half, b0, nb, x, d, n, acc); return;
        case EF_Q3K: dot_crumb<EF_Q3K, Rows>(half, b0, nb, x, d, n, acc); return;
        case EF_IQ2S: dot_grid8<EF_IQ2S, Rows>(half, b0, nb, x, d, n, acc); return;
        case EF_IQ2XS: dot_grid8<EF_IQ2XS, Rows>(half, b0, nb, x, d, n, acc); return;
        case EF_IQ2XXS: dot_grid8<EF_IQ2XXS, Rows>(half, b0, nb, x, d, n, acc); return;
        case EF_IQ1S: dot_grid8<EF_IQ1S, Rows>(half, b0, nb, x, d, n, acc); return;
        default: dot_crumb<EF_Q2K, Rows>(half, b0, nb, x, d, n, acc); return;
    }
}
// acc[k] += (row r of a half in format f) . x[k], int8 activations in pair order
inline void row_dot_i8(int f, const uint8_t* half, int64_t r, int nb, const int8_t* const* x, const float* const* d, int n, float* acc) {
    if (n == 1) row_dot_fmt<1>(f, half, r, nb, x, d, n, acc);
    else if (n == 2) row_dot_fmt<2>(f, half, r, nb, x, d, n, acc);
    else row_dot_fmt<0>(f, half, r, nb, x, d, n, acc);
}
#endif
}  // namespace

CpuExperts::CpuExperts(int threads, const std::vector<int>& cpus) : n_(threads < 1 ? 1 : threads), cpus_(cpus) {
#if defined(NC_I8)
    int8_ = !(std::getenv("NC_CPU_FLOAT") && std::atoi(std::getenv("NC_CPU_FLOAT")));
#else
    int8_ = false;
#endif
    wout_.assign((size_t) n_ * MAXT_CPU * LATENT, 0.f);
    for (int i = 1; i < n_; ++i) th_.emplace_back([this, i] { work(i); });
}

void CpuExperts::pin_caller() {
    if (cpus_.empty()) return;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus_[0], &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

CpuExperts::~CpuExperts() {
    quit_.store(true);
    signal_go();
    for (auto& t : th_) t.join();
}

void CpuExperts::barrier() {
    const int gen = bar_gen_.load(std::memory_order_acquire);
    if (bar_cnt_.fetch_add(1, std::memory_order_acq_rel) == n_ - 1) {
        bar_cnt_.store(0, std::memory_order_relaxed);
        bar_gen_.fetch_add(1, std::memory_order_acq_rel);
    } else {
        while (bar_gen_.load(std::memory_order_acquire) == gen) { _mm_pause(); }
    }
}

void CpuExperts::phase_up(int id) {
    const CpuJob& j = *job_;
    // rows of every task's up matrix, split evenly over the workers: unit = (task, 64-row chunk)
    const int chunks = FF_EXP / 64;
    const int units = (int) tasks_.size() * chunks;
    for (int u = id; u < units; u += n_) {
        const Task& tk = tasks_[(size_t) (u / chunks)];
        const int r0 = (u % chunks) * 64;
        const uint8_t* base = j.pool + (size_t) j.hslot[tk.e] * UNIT;
        const float* x[MAXT_CPU];
        for (int k = 0; k < tk.nt; ++k) x[k] = j.latent + (size_t) tk.t[k] * LATENT;
        float* h = h_.data() + (size_t) h_off_[(size_t) (u / chunks)] * FF_EXP;
        constexpr int NB = LATENT / 32;
        for (int r = r0; r < r0 + 64; ++r) {
            float acc[MAXT_CPU] = {};
            if (j.lay.up == EF_MXFP4) row_dot(base + (size_t) r * NB * 16, base + MX_SC + (size_t) r * NB, NB, x, tk.nt, acc);
            else row_dot_any(j.lay.up, base, r, NB, x, tk.nt, acc);
            for (int k = 0; k < tk.nt; ++k) h[(size_t) k * FF_EXP + r] = relu2c(acc[k]);
        }
        if (j.lay.mx4c_down) {
            const size_t ti = (size_t) (u / chunks);
            for (int half = 0; half < 2; ++half) {
                const int b = (u % chunks) * 2 + half;
                uint32_t m = 0;
                for (int jj = 0; jj < 32; ++jj) {
                    bool nz = false;
                    for (int k = 0; k < tk.nt; ++k) if (h[(size_t) k * FF_EXP + b * 32 + jj] != 0.f) { nz = true; break; }
                    if (nz) m |= (1u << jj);
                }
                nz_mask_[ti * (FF_EXP / 32) + (size_t) b] = m;
            }
        }
    }
}

void CpuExperts::phase_down(int id) {
    const CpuJob& j = *job_;
    // output rows split over the workers; each worker walks every task for its rows (so out needs no atomics)
    const int per = (LATENT + n_ - 1) / n_;
    const int r0 = id * per, r1 = r0 + per < LATENT ? r0 + per : LATENT;
    for (size_t ti = 0; ti < tasks_.size(); ++ti) {
        const Task& tk = tasks_[ti];
        const uint8_t* dn = j.pool + (size_t) j.hslot[tk.e] * UNIT + j.lay.dn_off();
        const float* x[MAXT_CPU];
        for (int k = 0; k < tk.nt; ++k) x[k] = h_.data() + (size_t) (h_off_[ti] + k) * FF_EXP;
        constexpr int NB = FF_EXP / 32;
        for (int r = r0; r < r1; ++r) {
            float acc[MAXT_CPU] = {};
            if (j.lay.down == EF_MXFP4) row_dot(dn + (size_t) r * NB * 16, dn + MX_SC + (size_t) r * NB, NB, x, tk.nt, acc);
            else row_dot_any(j.lay.down, dn, r, NB, x, tk.nt, acc);
            for (int k = 0; k < tk.nt; ++k) j.out[(size_t) tk.t[k] * LATENT + r] += tk.w[k] * acc[k];
        }
    }
}

void CpuExperts::phase_up_i8(int id) {
#if defined(NC_I8)
    (void) id;
    const CpuJob& j = *job_;
    const int chunks = FF_EXP / 32;   // 32-row units: one int8 block of h each
    const int units = (int) tasks_.size() * chunks;
    const int grain = tasks_.size() >= 4 ? 4 : 2;   // 128-row contiguous grabs keep HW prefetcher hot + balance mixed nt!
    constexpr int NB = LATENT / 32;
    int copied=-1;
    alignas(64) int8_t pxq[4][LATENT];
    alignas(64) float pxd[4][(LATENT / 64) * 16];
    for (;;) {
        const int u0 = up_next_.fetch_add(grain, std::memory_order_relaxed);
        if (u0 >= units) break;
        const int u1 = u0 + grain < units ? u0 + grain : units;
        for (int u = u0; u < u1; ++u) {
            const Task& tk = tasks_[(size_t) (u / chunks)];
            const int ch = u % chunks, r0 = ch * 32;
            const uint8_t* base = j.pool + (size_t) j.hslot[tk.e] * UNIT;
            const int8_t* x[MAXT_CPU]; const float* xd[MAXT_CPU];
            for (int k = 0; k < tk.nt; ++k) {
                if (k < 4) {   // a private copy: shared activation lines read by every worker cost far more than the copy
                    if (copied!=u/chunks) {
                        std::memcpy(pxq[k], xq_.data() + (size_t) tk.t[k] * LATENT, LATENT);
                        std::memcpy(pxd[k], xd_.data() + (size_t) tk.t[k] * (LATENT / 64) * 16, sizeof(pxd[k]));
                    }
                    x[k] = pxq[k]; xd[k] = pxd[k];
                } else { x[k] = xq_.data() + (size_t) tk.t[k] * LATENT; xd[k] = xd_.data() + (size_t) tk.t[k] * (LATENT / 64) * 16; }
            }
            copied=u/chunks;
            float hv[MAXT_CPU][32];
#if defined(__AVX512BW__)
            if (j.lay.up == EF_MXFP4) {
                if (tk.nt == 1)      for (int r = 0; r < 32; r += 4) dot_up4_avx512<1>(base, r0 + r, x, xd, 1, hv, r);
                else if (tk.nt == 2) for (int r = 0; r < 32; r += 4) dot_up4_avx512<2>(base, r0 + r, x, xd, 2, hv, r);
                else if (tk.nt == 3) for (int r = 0; r < 32; r += 4) dot_up4_avx512<3>(base, r0 + r, x, xd, 3, hv, r);
                else if (tk.nt == 4) for (int r = 0; r < 32; r += 4) dot_up4_avx512<4>(base, r0 + r, x, xd, 4, hv, r);
                else                 for (int r = 0; r < 32; r += 2) dot_up2_avx512(base, r0 + r, x, xd, tk.nt, hv, r);
            } else
#endif
            {
#if defined(NC_I8_AVX512)
                if (x_order(j.lay.up) != XO_PAIR) {
                    float* o[MAXT_CPU]; for (int k = 0; k < tk.nt; ++k) o[k] = hv[k];
                    book_rows_i8(j.lay.up, base, r0, 32, NB, x, xd, tk.nt, o);
                } else
#endif
                for (int r = r0; r < r0 + 32; ++r) {
                    float acc[MAXT_CPU] = {};
                    row_dot_i8(j.lay.up, base, r, NB, x, xd, tk.nt, acc);
                    for (int k = 0; k < tk.nt; ++k) hv[k][r - r0] = acc[k];
                }
            }
            for (int k = 0; k < tk.nt; ++k) relu2c_rows(hv[k], 32);
            if (j.lay.mx4c_down) {
                uint32_t m = 0;
#if defined(__AVX512F__)
                const __m512 z = _mm512_setzero_ps();
                for (int k = 0; k < tk.nt; ++k) {
                    const size_t row = (size_t) h_off_[(size_t) (u / chunks)] + k;
                    const __m512 v0 = _mm512_loadu_ps(hv[k]);
                    const __m512 v1 = _mm512_loadu_ps(hv[k] + 16);
                    _mm512_storeu_ps(h_.data() + row * FF_EXP + r0, v0);
                    _mm512_storeu_ps(h_.data() + row * FF_EXP + r0 + 16, v1);
                    m |= (uint32_t) _mm512_cmp_ps_mask(v0, z, _CMP_NEQ_OQ);
                    m |= (uint32_t) _mm512_cmp_ps_mask(v1, z, _CMP_NEQ_OQ) << 16;
                }
#else
                for (int k = 0; k < tk.nt; ++k) {
                    const size_t row = (size_t) h_off_[(size_t) (u / chunks)] + k;
                    m |= quant_pos_block(hv[k], hq_.data() + row * FF_EXP + r0, &hd_[row * (FF_EXP / 32) + (size_t) ch]);
                }
#endif
                nz_mask_[(size_t) (u / chunks) * (FF_EXP / 32) + (size_t) ch] = m;
            } else {
                // this unit's 32 h values are one int8 block of the task row
                for (int k = 0; k < tk.nt; ++k) {
                    const size_t row = (size_t) h_off_[(size_t) (u / chunks)] + k;
                    quant_block_for(j.lay.down, hv[k], ch, hq_.data() + row * FF_EXP, hd_.data() + row * (FF_EXP / 64) * 16);
                }
            }
        }
    }
#else
    (void) id;
#endif
}

#if defined(__AVX512BW__)
template <int Rows>
static inline void mx4c_strip64_avx512(const uint8_t* dn, int rt, int q4, const uint32_t* nz_mask,
                                       const float* const* hp, const float* wt, int nt, float* const* outp) {
    if constexpr (Rows != 0) nt = Rows;
    constexpr int NB = FF_EXP / 32;
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                         0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i deint = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
                                           0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m512i one32 = _mm512_set1_epi32(1), two32 = _mm512_set1_epi32(2), sub32 = _mm512_set1_epi32(0x00200000);
    auto e8m0_16 = [&](__m128i u) -> __m512 {
        const __m512i e = _mm512_cvtepu8_epi32(u);
        const __m512i big = _mm512_slli_epi32(_mm512_sub_epi32(e, one32), 23);
        const __m512i small = _mm512_sllv_epi32(sub32, e);
        return _mm512_castsi512_ps(_mm512_mask_blend_epi32(_mm512_cmplt_epi32_mask(e, two32), big, small));
    };
    constexpr int NR = Rows ? Rows : 2;
    __m512 a0[NR], a1[NR], a2[NR], a3[NR];
    for (int k = 0; k < nt; ++k) {
        a0[k] = a1[k] = a2[k] = a3[k] = _mm512_setzero_ps();
    }
    const int byte_off = q4 * 32, sc_off = q4 * 64;
    for (int b = 0; b < NB; ++b) {
        uint32_t mask = nz_mask[b];
        if (!mask) continue;
        const size_t tile = (size_t) b * 3 + (size_t) rt;
        const uint8_t* tbase = dn + tile * (32 * 128) + byte_off;
        const uint8_t* sp = dn + MX_SC + tile * 256 + sc_off;
        _mm_prefetch((const char*) sp, _MM_HINT_T0);
        __m512 b0[NR], b1[NR], b2[NR], b3[NR];
        for (int k = 0; k < nt; ++k) b0[k] = b1[k] = b2[k] = b3[k] = _mm512_setzero_ps();
        while (mask) {
            const int j = __builtin_ctz(mask);
            mask &= mask - 1;
            if (mask) {
                const int jn = __builtin_ctz(mask);
                _mm_prefetch((const char*) (tbase + (size_t) jn * 128), _MM_HINT_T0);
            }
            const __m256i q32 = _mm256_loadu_si256((const __m256i*) (tbase + (size_t) j * 128));
            const __m256i lo_i8 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q32, m4));
            const __m256i hi_i8 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q32, 4), m4));
            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(lo_i8)));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(lo_i8, 1)));
            const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(hi_i8)));
            const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(hi_i8, 1)));
            const int col = b * 32 + j;
            for (int k = 0; k < nt; ++k) {
                const __m512 hv = _mm512_set1_ps(hp[k][col]);
                b0[k] = _mm512_fmadd_ps(w0, hv, b0[k]);
                b1[k] = _mm512_fmadd_ps(w1, hv, b1[k]);
                b2[k] = _mm512_fmadd_ps(w2, hv, b2[k]);
                b3[k] = _mm512_fmadd_ps(w3, hv, b3[k]);
            }
        }
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*) sp), deint), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*) (sp + 32)), deint), 0xD8);
        const __m512 se0 = e8m0_16(_mm256_castsi256_si128(p01));
        const __m512 so0 = e8m0_16(_mm256_extracti128_si256(p01, 1));
        const __m512 se1 = e8m0_16(_mm256_castsi256_si128(p23));
        const __m512 so1 = e8m0_16(_mm256_extracti128_si256(p23, 1));
        for (int k = 0; k < nt; ++k) {
            a0[k] = _mm512_fmadd_ps(b0[k], se0, a0[k]);
            a1[k] = _mm512_fmadd_ps(b1[k], se1, a1[k]);
            a2[k] = _mm512_fmadd_ps(b2[k], so0, a2[k]);
            a3[k] = _mm512_fmadd_ps(b3[k], so1, a3[k]);
        }
    }
    const __m512i plo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i phi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    for (int k = 0; k < nt; ++k) {
        const __m512 wv = _mm512_set1_ps(wt[k]);
        float* o = outp[k];
        _mm512_storeu_ps(o + 0,  _mm512_fmadd_ps(_mm512_permutex2var_ps(a0[k], plo, a2[k]), wv, _mm512_loadu_ps(o + 0)));
        _mm512_storeu_ps(o + 16, _mm512_fmadd_ps(_mm512_permutex2var_ps(a0[k], phi, a2[k]), wv, _mm512_loadu_ps(o + 16)));
        _mm512_storeu_ps(o + 32, _mm512_fmadd_ps(_mm512_permutex2var_ps(a1[k], plo, a3[k]), wv, _mm512_loadu_ps(o + 32)));
        _mm512_storeu_ps(o + 48, _mm512_fmadd_ps(_mm512_permutex2var_ps(a1[k], phi, a3[k]), wv, _mm512_loadu_ps(o + 48)));
    }
}
// True single-pass 128-row (64-byte = 1 exact cache line!) AVX-512 MX4C-256 down kernel for nt=1.
// Reads each active 64B cache line ONCE from DRAM (eliminates 2x cache-line refetches and 2x scale/mask unpack).
static inline void mx4c_strip128_nt1_avx512(const uint8_t* dn, int rt, int half, const uint32_t* nz_mask,
                                            const float* hp, float wt, float* outp) {
    constexpr int NB = FF_EXP / 32;
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                         0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i deint = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
                                           0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m512i one32 = _mm512_set1_epi32(1), two32 = _mm512_set1_epi32(2), sub32 = _mm512_set1_epi32(0x00200000);
    auto e8m0_16 = [&](__m128i u) -> __m512 {
        const __m512i e = _mm512_cvtepu8_epi32(u);
        const __m512i big = _mm512_slli_epi32(_mm512_sub_epi32(e, one32), 23);
        const __m512i small = _mm512_sllv_epi32(sub32, e);
        return _mm512_castsi512_ps(_mm512_mask_blend_epi32(_mm512_cmplt_epi32_mask(e, two32), big, small));
    };
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
    const int byte_off = half * 64, sc_off = half * 128;
    for (int b = 0; b < NB; ++b) {
        uint32_t mask = nz_mask[b];
        if (!mask) continue;
        const size_t tile = (size_t) b * 3 + (size_t) rt;
        const uint8_t* tbase = dn + tile * (32 * 128) + byte_off;
        const uint8_t* sp = dn + MX_SC + tile * 256 + sc_off;
        _mm_prefetch((const char*) sp, _MM_HINT_T0);
        _mm_prefetch((const char*) (sp + 64), _MM_HINT_T0);
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
        __m512 b4 = _mm512_setzero_ps(), b5 = _mm512_setzero_ps(), b6 = _mm512_setzero_ps(), b7 = _mm512_setzero_ps();
        while (mask) {
            const int j = __builtin_ctz(mask);
            mask &= mask - 1;
            if (mask) {
                const int jn = __builtin_ctz(mask);
                _mm_prefetch((const char*) (tbase + (size_t) jn * 128), _MM_HINT_T0);
                const uint32_t m2 = mask & (mask - 1);
                if (m2) _mm_prefetch((const char*) (tbase + (size_t) __builtin_ctz(m2) * 128), _MM_HINT_T0);
            }
            const __m512 hv = _mm512_set1_ps(hp[b * 32 + j]);
            const uint8_t* cp = tbase + (size_t) j * 128;
            const __m256i q0 = _mm256_loadu_si256((const __m256i*) cp);
            const __m256i q1 = _mm256_loadu_si256((const __m256i*) (cp + 32));
            const __m256i lo0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m4));
            const __m256i hi0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4));
            b0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(lo0))), hv, b0);
            b1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(lo0, 1))), hv, b1);
            b2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(hi0))), hv, b2);
            b3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(hi0, 1))), hv, b3);
            const __m256i lo1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q1, m4));
            const __m256i hi1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4));
            b4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(lo1))), hv, b4);
            b5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(lo1, 1))), hv, b5);
            b6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(hi1))), hv, b6);
            b7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(hi1, 1))), hv, b7);
        }
        const __m256i p0 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*) (sp + 0)), deint), 0xD8);
        const __m256i p1 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*) (sp + 32)), deint), 0xD8);
        const __m256i p2 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*) (sp + 64)), deint), 0xD8);
        const __m256i p3 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*) (sp + 96)), deint), 0xD8);
        a0 = _mm512_fmadd_ps(b0, e8m0_16(_mm256_castsi256_si128(p0)), a0);
        a2 = _mm512_fmadd_ps(b2, e8m0_16(_mm256_extracti128_si256(p0, 1)), a2);
        a1 = _mm512_fmadd_ps(b1, e8m0_16(_mm256_castsi256_si128(p1)), a1);
        a3 = _mm512_fmadd_ps(b3, e8m0_16(_mm256_extracti128_si256(p1, 1)), a3);
        a4 = _mm512_fmadd_ps(b4, e8m0_16(_mm256_castsi256_si128(p2)), a4);
        a6 = _mm512_fmadd_ps(b6, e8m0_16(_mm256_extracti128_si256(p2, 1)), a6);
        a5 = _mm512_fmadd_ps(b5, e8m0_16(_mm256_castsi256_si128(p3)), a5);
        a7 = _mm512_fmadd_ps(b7, e8m0_16(_mm256_extracti128_si256(p3, 1)), a7);
    }
    const __m512i plo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i phi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    const __m512 wv = _mm512_set1_ps(wt);
    _mm512_storeu_ps(outp + 0,   _mm512_fmadd_ps(_mm512_permutex2var_ps(a0, plo, a2), wv, _mm512_loadu_ps(outp + 0)));
    _mm512_storeu_ps(outp + 16,  _mm512_fmadd_ps(_mm512_permutex2var_ps(a0, phi, a2), wv, _mm512_loadu_ps(outp + 16)));
    _mm512_storeu_ps(outp + 32,  _mm512_fmadd_ps(_mm512_permutex2var_ps(a1, plo, a3), wv, _mm512_loadu_ps(outp + 32)));
    _mm512_storeu_ps(outp + 48,  _mm512_fmadd_ps(_mm512_permutex2var_ps(a1, phi, a3), wv, _mm512_loadu_ps(outp + 48)));
    _mm512_storeu_ps(outp + 64,  _mm512_fmadd_ps(_mm512_permutex2var_ps(a4, plo, a6), wv, _mm512_loadu_ps(outp + 64)));
    _mm512_storeu_ps(outp + 80,  _mm512_fmadd_ps(_mm512_permutex2var_ps(a4, phi, a6), wv, _mm512_loadu_ps(outp + 80)));
    _mm512_storeu_ps(outp + 96,  _mm512_fmadd_ps(_mm512_permutex2var_ps(a5, plo, a7), wv, _mm512_loadu_ps(outp + 96)));
    _mm512_storeu_ps(outp + 112, _mm512_fmadd_ps(_mm512_permutex2var_ps(a5, phi, a7), wv, _mm512_loadu_ps(outp + 112)));
}

// 256-bit YMM FMA version (optional NC_CPU_YMM=1 to test avoiding Skylake-X License-2 AVX-512 heavy FMA throttling)
static inline void mx4c_strip64_nt1_ymm(const uint8_t* dn, int rt, int q4, const uint32_t* nz_mask,
                                        const float* hp, float wt, float* outp) {
    constexpr int NB = FF_EXP / 32;
    const __m128i m4 = _mm_set1_epi8(15);
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i deint = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i one32 = _mm256_set1_epi32(1), two32 = _mm256_set1_epi32(2), sub32 = _mm256_set1_epi32(0x00200000);
    auto e8m0_8 = [&](__m128i u) -> __m256 {
        const __m256i e = _mm256_cvtepu8_epi32(u);
        const __m256i big = _mm256_slli_epi32(_mm256_sub_epi32(e, one32), 23);
        const __m256i small = _mm256_sllv_epi32(sub32, e);
        return _mm256_castsi256_ps(_mm256_blendv_epi8(big, small, _mm256_cmpgt_epi32(two32, e)));
    };
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
    const int byte_off = q4 * 32, sc_off = q4 * 64;
    for (int b = 0; b < NB; ++b) {
        uint32_t mask = nz_mask[b];
        if (!mask) continue;
        const size_t tile = (size_t) b * 3 + (size_t) rt;
        const uint8_t* tbase = dn + tile * (32 * 128) + byte_off;
        const uint8_t* sp = dn + MX_SC + tile * 256 + sc_off;
        _mm_prefetch((const char*) sp, _MM_HINT_T0);
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        __m256 b4 = _mm256_setzero_ps(), b5 = _mm256_setzero_ps(), b6 = _mm256_setzero_ps(), b7 = _mm256_setzero_ps();
        while (mask) {
            const int j = __builtin_ctz(mask);
            mask &= mask - 1;
            if (mask) _mm_prefetch((const char*) (tbase + (size_t) __builtin_ctz(mask) * 128), _MM_HINT_T0);
            const __m256 hv = _mm256_set1_ps(hp[b * 32 + j]);
            const uint8_t* cp = tbase + (size_t) j * 128;
            const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
            const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
            const __m128i lo0 = _mm_shuffle_epi8(lut, _mm_and_si128(q0, m4));
            const __m128i hi0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q0, 4), m4));
            b0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), hv, b0);
            b1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))), hv, b1);
            b2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), hv, b2);
            b3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))), hv, b3);
            const __m128i lo1 = _mm_shuffle_epi8(lut, _mm_and_si128(q1, m4));
            const __m128i hi1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q1, 4), m4));
            b4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), hv, b4);
            b5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))), hv, b5);
            b6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), hv, b6);
            b7 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))), hv, b7);
        }
        const __m128i s0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*) (sp + 0)), deint);
        const __m128i s1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*) (sp + 16)), deint);
        const __m128i s2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*) (sp + 32)), deint);
        const __m128i s3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*) (sp + 48)), deint);
        a0 = _mm256_fmadd_ps(b0, e8m0_8(s0), a0); a2 = _mm256_fmadd_ps(b2, e8m0_8(_mm_srli_si128(s0, 8)), a2);
        a1 = _mm256_fmadd_ps(b1, e8m0_8(s1), a1); a3 = _mm256_fmadd_ps(b3, e8m0_8(_mm_srli_si128(s1, 8)), a3);
        a4 = _mm256_fmadd_ps(b4, e8m0_8(s2), a4); a6 = _mm256_fmadd_ps(b6, e8m0_8(_mm_srli_si128(s2, 8)), a6);
        a5 = _mm256_fmadd_ps(b5, e8m0_8(s3), a5); a7 = _mm256_fmadd_ps(b7, e8m0_8(_mm_srli_si128(s3, 8)), a7);
    }
    const __m256 wv = _mm256_set1_ps(wt);
    auto store16 = [&](__m256 ev, __m256 od, float* o) {
        const __m256 lo = _mm256_unpacklo_ps(ev, od);   // [e0,o0,e1,o1 | e4,o4,e5,o5]
        const __m256 hi = _mm256_unpackhi_ps(ev, od);   // [e2,o2,e3,o3 | e6,o6,e7,o7]
        const __m256 r0 = _mm256_permute2f128_ps(lo, hi, 0x20);
        const __m256 r1 = _mm256_permute2f128_ps(lo, hi, 0x31);
        _mm256_storeu_ps(o + 0, _mm256_fmadd_ps(r0, wv, _mm256_loadu_ps(o + 0)));
        _mm256_storeu_ps(o + 8, _mm256_fmadd_ps(r1, wv, _mm256_loadu_ps(o + 8)));
    };
    store16(a0, a2, outp + 0);
    store16(a1, a3, outp + 16);
    store16(a4, a6, outp + 32);
    store16(a5, a7, outp + 48);
}

#endif

bool CpuExperts::mx4c_int8() const {
#if defined(NC_I8_AVX2)
    return int8_;
#else
    return false;
#endif
}

void CpuExperts::phase_down_mx4c(int id) {
    const CpuJob& j = *job_;
    float* wbuf = wout_.data() + (size_t) id * MAXT_CPU * LATENT;
    std::memset(wbuf, 0, sizeof(float) * (size_t) j.T * LATENT);
    const int n_tasks = (int) tasks_.size();
    const bool use128 = (n_tasks >= 2);
    const int strips = use128 ? 6 : 12;   // 6 x 128-row exact 64B cache-line strips when >=2 experts, else 12 x 64-row strips
    const int units = n_tasks * strips;
#if defined(__AVX512BW__)
    static const bool use_ymm = std::getenv("NC_CPU_YMM") && std::atoi(std::getenv("NC_CPU_YMM")) != 0;
#endif
    for (;;) {
        const int u = dn_next_.fetch_add(1, std::memory_order_relaxed);
        if (u >= units) break;
        const int ti = u / strips;
        const int st = u % strips;
        const Task& tk = tasks_[(size_t) ti];
        const uint8_t* dn = j.pool + (size_t) j.hslot[tk.e] * UNIT + j.lay.dn_off();
        const uint32_t* nzm = nz_mask_.data() + (size_t) ti * (FF_EXP / 32);
        const int rt = use128 ? (st >> 1) : (st >> 2);
#if defined(__AVX512BW__)
        if (use128 && tk.nt == 1 && !use_ymm) {
            const int half = st & 1;
            const int r_base = rt * 256 + half * 128;
            const float* hp = h_.data() + (size_t) h_off_[(size_t) ti] * FF_EXP;
            mx4c_strip128_nt1_avx512(dn, rt, half, nzm, hp, tk.w[0], wbuf + (size_t) tk.t[0] * LATENT + r_base);
            continue;
        }
#endif
        const int q0 = use128 ? (st & 1) * 2 : (st & 3);
        const int q1 = use128 ? q0 + 2 : q0 + 1;
#if defined(NC_I8_AVX2)
        if (int8_) {
            const int8_t* hq[MAXT_CPU]; const float* hd[MAXT_CPU]; float* op[MAXT_CPU];
            for (int k = 0; k < tk.nt; ++k) {
                const size_t row = (size_t) h_off_[(size_t) ti] + k;
                hq[k] = hq_.data() + row * FF_EXP; hd[k] = hd_.data() + row * (FF_EXP / 32); op[k] = wbuf + (size_t) tk.t[k] * LATENT + rt * 256 + q0 * 64;
            }
            if (tk.nt == 1)      mx4c_down_avx2<1>(dn, rt, q0, q1, nzm, hq, hd, tk.w, 1, op);
            else if (tk.nt == 2) mx4c_down_avx2<2>(dn, rt, q0, q1, nzm, hq, hd, tk.w, 2, op);
            else                 mx4c_down_avx2<0>(dn, rt, q0, q1, nzm, hq, hd, tk.w, tk.nt, op);
            continue;
        }
#endif
        for (int q4 = q0; q4 < q1; ++q4) {
            const int r_base = rt * 256 + q4 * 64;
#if defined(__AVX512BW__)
            const float* hp[MAXT_CPU];
            float* op[MAXT_CPU];
            for (int k = 0; k < tk.nt; ++k) {
                hp[k] = h_.data() + (size_t) (h_off_[(size_t) ti] + k) * FF_EXP;
                op[k] = wbuf + (size_t) tk.t[k] * LATENT + r_base;
            }
            if (tk.nt == 1) {
                if (use_ymm) mx4c_strip64_nt1_ymm(dn, rt, q4, nzm, hp[0], tk.w[0], op[0]);
                else         mx4c_strip64_avx512<1>(dn, rt, q4, nzm, hp, tk.w, 1, op);
            }
            else if (tk.nt == 2) mx4c_strip64_avx512<2>(dn, rt, q4, nzm, hp, tk.w, 2, op);
            else if (tk.nt == 3) mx4c_strip64_avx512<3>(dn, rt, q4, nzm, hp, tk.w, 3, op);
            else {
                for (int k0 = 0; k0 < tk.nt; k0 += 2) {
                    const int nk = (tk.nt - k0 >= 2) ? 2 : 1;
                    if (nk == 2) mx4c_strip64_avx512<2>(dn, rt, q4, nzm, hp + k0, tk.w + k0, 2, op + k0);
                    else         mx4c_strip64_avx512<1>(dn, rt, q4, nzm, hp + k0, tk.w + k0, 1, op + k0);
                }
            }
#else
            constexpr int NB = FF_EXP / 32;
            const int byte_off = q4 * 32, sc_off = q4 * 64;
            for (int k = 0; k < tk.nt; ++k) {
                const float* hp = h_.data() + (size_t) (h_off_[(size_t) ti] + k) * FF_EXP;
                float a[64] = {};
                for (int b = 0; b < NB; ++b) {
                    uint32_t mask = nzm[b];
                    if (!mask) continue;
                    const size_t tile = (size_t) b * 3 + (size_t) rt;
                    const uint8_t* tbase = dn + tile * (32 * 128) + byte_off;
                    const uint8_t* sp = dn + MX_SC + tile * 256 + sc_off;
                    float ba[64] = {};
                    while (mask) {
                        const int jj = __builtin_ctz(mask);
                        mask &= mask - 1;
                        const float hv = hp[b * 32 + jj];
                        if (hv == 0.f) continue;
                        const uint8_t* cp = tbase + (size_t) jj * 128;
                        for (int m = 0; m < 32; ++m) {
                            const uint8_t q = cp[m];
                            ba[2 * m]     += hv * KV[q & 15];
                            ba[2 * m + 1] += hv * KV[q >> 4];
                        }
                    }
                    for (int r = 0; r < 64; ++r) a[r] += ba[r] * e8m0_half(sp[r]);
                }
                float* op = wbuf + (size_t) tk.t[k] * LATENT + r_base;
                for (int r = 0; r < 64; ++r) op[r] += tk.w[k] * a[r];
            }
#endif
        }
    }
}

void CpuExperts::phase_down_i8(int id) {
#if defined(NC_I8)
    const CpuJob& j = *job_;
    const int r0=16*split_begin(LATENT/16,n_,id), r1=16*split_begin(LATENT/16,n_,id+1);
    constexpr int NB = FF_EXP / 32;
    alignas(64) int8_t pq[4][FF_EXP];                  // this thread's copy of up to 4 task rows of h at a time
    alignas(64) float pd[4][(FF_EXP / 64) * 16];
    for (size_t ti = 0; ti < tasks_.size(); ++ti) {
        const Task& tk = tasks_[ti];
        const uint8_t* dn = j.pool + (size_t) j.hslot[tk.e] * UNIT + j.lay.dn_off();
        const int8_t* x[MAXT_CPU]; const float* xd[MAXT_CPU];
        for (int k = 0; k < tk.nt; ++k) {
            const size_t row = (size_t) h_off_[ti] + k;
            if (k < 4) {
                std::memcpy(pq[k], hq_.data() + row * FF_EXP, FF_EXP);
                std::memcpy(pd[k], hd_.data() + row * (FF_EXP / 64) * 16, sizeof(pd[k]));
                x[k] = pq[k]; xd[k] = pd[k];
            } else { x[k] = hq_.data() + row * FF_EXP; xd[k] = hd_.data() + row * (FF_EXP / 64) * 16; }
        }
#if defined(NC_I8_AVX512)
        if (x_order(j.lay.down) != XO_PAIR) {
            alignas(64) float v[MAXT_CPU][64]; float* o[MAXT_CPU]; for (int k = 0; k < tk.nt; ++k) o[k] = v[k];
            for (int r = r0; r < r1; r += 64) {
                const int n = std::min(64, r1 - r);
                book_rows_i8(j.lay.down, dn, r, n, NB, x, xd, tk.nt, o);
                for (int k = 0; k < tk.nt; ++k) { float* y = j.out + (size_t) tk.t[k] * LATENT + r; for (int i = 0; i < n; ++i) y[i] += tk.w[k] * v[k][i]; }
            }
            continue;
        }
#endif
        for (int r = r0; r < r1; ++r) {
            float acc[MAXT_CPU] = {};
            row_dot_i8(j.lay.down, dn, r, NB, x, xd, tk.nt, acc);
            for (int k = 0; k < tk.nt; ++k) j.out[(size_t) tk.t[k] * LATENT + r] += tk.w[k] * acc[k];
        }
    }
#else
    (void) id;
#endif
}

// Workers spin between the layers of a forward and between forwards; an idle engine must not keep the cores busy.
uint32_t CpuExperts::wait_go(uint32_t seen) {
    static_assert(sizeof go_ == 4, "futex word");
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 1;; ++i) {
        const uint32_t g = go_.load(std::memory_order_acquire);
        if (g != seen) return g;
        _mm_pause();
        if (i % 1024 == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(IDLE_SPIN_MS)) break;
    }
    asleep_.fetch_add(1);              // seq_cst on both sides: signal_go sees this, or the kernel sees the new go_
    uint32_t g;
    while ((g = go_.load()) == seen) syscall(SYS_futex, (uint32_t*) &go_, FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
    asleep_.fetch_sub(1);
    return g;
}

void CpuExperts::signal_go() {
    go_.fetch_add(1);
    if (asleep_.load() > 0) syscall(SYS_futex, (uint32_t*) &go_, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

void CpuExperts::work(int id) {
    if (!cpus_.empty() && id < (int) cpus_.size()) {
        cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus_[(size_t) id], &s);
        pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    }
    uint32_t seen = 0;
    for (;;) {
        seen = wait_go(seen);
        if (quit_.load()) return;
        if (fn_) (*fn_)(id);
        else if (job_->lay.mx4c_down) {
            if (int8_) phase_up_i8(id); else phase_up(id);
            barrier();
            phase_down_mx4c(id);
        }
        else if (int8_) { phase_up_i8(id); barrier(); phase_down_i8(id); }
        else { phase_up(id); barrier(); phase_down(id); }
        done_.fetch_add(1, std::memory_order_acq_rel);
    }
}

void CpuExperts::run_fn(const std::function<void(int)>& f) {
    fn_ = &f;
    done_.store(0);
    signal_go();
    f(0);
    while (done_.load(std::memory_order_acquire) != (uint32_t) (n_ - 1)) { _mm_pause(); }
    fn_ = nullptr;
}

void CpuExperts::run(const CpuJob& job) {
    fn_ = nullptr;
    job_ = &job;
    tasks_.clear();
    // unique CPU experts of this job, each with the rows that chose it
    int where[N_EXPERT];
    for (int e = 0; e < N_EXPERT; ++e) where[e] = -1;
    for (int t = 0; t < job.T; ++t)
        for (int k = 0; k < N_USED; ++k) {
            const int e = job.ids[t * N_USED + k];
            if (job.hslot[e] < 0) continue;
            if (where[e] < 0) { where[e] = (int) tasks_.size(); tasks_.push_back(Task{e, 0, {}, {}}); }
            Task& tk = tasks_[(size_t) where[e]];
            tk.t[tk.nt] = t; tk.w[tk.nt] = job.wts[t * N_USED + k]; ++tk.nt;
        }
    h_off_.resize(tasks_.size());
    int rows = 0;
    for (size_t i = 0; i < tasks_.size(); ++i) { h_off_[i] = rows; rows += tasks_[i].nt; }
    if ((int) h_.size() < rows * FF_EXP) h_.resize((size_t) rows * FF_EXP);
    if (job.lay.mx4c_down && nz_mask_.size() < tasks_.size() * (FF_EXP / 32))
        nz_mask_.resize(tasks_.size() * (FF_EXP / 32));
#if defined(NC_I8)
    if (int8_) {
#if defined(NC_I8_AVX2)
        const bool quantized = true;
#else
        const bool quantized = !job.lay.mx4c_down;   // AVX-512 multiplies the column-tiled layout with the activations as floats
#endif
        if (quantized && (int) hq_.size() < rows * FF_EXP) { hq_.resize((size_t) rows * FF_EXP); hd_.resize((size_t) rows * (FF_EXP / 64) * 16); }
        if ((int) xq_.size() < job.T * LATENT) { xq_.resize((size_t) job.T * LATENT); xd_.resize((size_t) job.T * (LATENT / 64) * 16); }
        for (int t = 0; t < job.T; ++t)
            for (int b = 0; b < LATENT / 32; ++b) quant_block_for(job.lay.up, job.latent + (size_t) t * LATENT + b * 32, b, xq_.data() + (size_t) t * LATENT, xd_.data() + (size_t) t * (LATENT / 64) * 16);
    }
#endif
    std::memset(job.out, 0, sizeof(float) * (size_t) job.T * LATENT);
    if (tasks_.empty()) return;
    n_experts += (long) tasks_.size();
    up_next_.store(0, std::memory_order_relaxed);
    dn_next_.store(0, std::memory_order_relaxed);
    done_.store(0);
    signal_go();
    const auto c0 = std::chrono::steady_clock::now();
    if (int8_) phase_up_i8(0); else phase_up(0);
    const auto c1 = std::chrono::steady_clock::now();
    barrier();
    const auto c2 = std::chrono::steady_clock::now();
    if (job.lay.mx4c_down) phase_down_mx4c(0);
    else if (int8_) phase_down_i8(0);
    else phase_down(0);
    const auto c3 = std::chrono::steady_clock::now();
    while (done_.load(std::memory_order_acquire) != (uint32_t) (n_ - 1)) { _mm_pause(); }
    if (job.lay.mx4c_down) {
        const size_t ntot = (size_t) job.T * LATENT;
#if defined(__AVX512F__)
        for (size_t i = 0; i < ntot; i += 16) {
            __m512 s = _mm512_loadu_ps(wout_.data() + i);
            for (int w = 1; w < n_; ++w) s = _mm512_add_ps(s, _mm512_loadu_ps(wout_.data() + (size_t) w * MAXT_CPU * LATENT + i));
            _mm512_storeu_ps(job.out + i, s);
        }
#else
        std::memcpy(job.out, wout_.data(), sizeof(float) * ntot);
        for (int w = 1; w < n_; ++w) { const float* s = wout_.data() + (size_t) w * MAXT_CPU * LATENT; for (size_t i = 0; i < ntot; ++i) job.out[i] += s[i]; }
#endif
    }
    const auto c4 = std::chrono::steady_clock::now();
    t_up += std::chrono::duration<double>(c1 - c0).count(); t_bar += std::chrono::duration<double>(c2 - c1).count();
    t_down += std::chrono::duration<double>(c3 - c2).count(); t_wait += std::chrono::duration<double>(c4 - c3).count();
}

#include "nc_cpu_prompt.inc"

void xreduce_rows(const uint16_t* const* part, int G, uint16_t* out, size_t n) {
#if defined(__AVX512F__)
    for (size_t i = 0; i < n; i += 16) {
        __m512 a = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (part[0] + i)));
        for (int g = 1; g < G; ++g) a = _mm512_add_ps(a, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (part[g] + i))));
        _mm256_storeu_si256((__m256i*) (out + i), _mm512_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#else
    for (size_t i = 0; i < n; i += 8) {
        __m256 a = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (part[0] + i)));
        for (int g = 1; g < G; ++g) a = _mm256_add_ps(a, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (part[g] + i))));
        _mm_storeu_si128((__m128i*) (out + i), _mm256_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#endif
}

void xreduce_rows_q8(const uint8_t* const* part, int G, uint8_t* out, size_t nrows, int W, size_t row_bytes) {
    // Chunk layout: 256 floats -> [256 B int8 q | 16 B (8 x fp16) scales] = 272 B (16B aligned).
    const int nc = W >> 8;
#if defined(__AVX512BW__)
    for (size_t r = 0; r < nrows; ++r) {
        const size_t ro = r * row_bytes;
        for (int c = 0; c < nc; ++c) {
            const size_t co = ro + (size_t) c * 272;
            uint8_t* oq = out + co;
            uint16_t* od = reinterpret_cast<uint16_t*>(oq + 256);
            for (int b = 0; b < 8; ++b) {
                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
                for (int g = 0; g < G; ++g) {
                    const uint8_t* p = part[g] + co;
                    const uint8_t* pq = p + (size_t) b * 32;
                    const __m256 sc = _mm256_set1_ps(_cvtsh_ss(reinterpret_cast<const uint16_t*>(p + 256)[b]));
                    s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (pq + 0)))), sc, s0);
                    s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (pq + 8)))), sc, s1);
                    s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (pq + 16)))), sc, s2);
                    s3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (pq + 24)))), sc, s3);
                }
                const __m256 sign = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
                __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(s0, sign), _mm256_and_ps(s1, sign)),
                                          _mm256_max_ps(_mm256_and_ps(s2, sign), _mm256_and_ps(s3, sign)));
                __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
                m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
                const float am = _mm_cvtss_f32(m4);
                const __m256 inv = _mm256_set1_ps(am > 0.f ? 127.f / am : 0.f);
                od[b] = _cvtss_sh(am * (1.f / 127.f), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                auto pack8 = [&](__m256 v) {
                    const __m256i i32 = _mm256_cvtps_epi32(_mm256_mul_ps(v, inv));
                    const __m128i i16 = _mm_packs_epi32(_mm256_castsi256_si128(i32), _mm256_extracti128_si256(i32, 1));
                    return _mm_packs_epi16(i16, i16);
                };
                _mm_storel_epi64((__m128i*) (oq + b * 32 + 0), pack8(s0));
                _mm_storel_epi64((__m128i*) (oq + b * 32 + 8), pack8(s1));
                _mm_storel_epi64((__m128i*) (oq + b * 32 + 16), pack8(s2));
                _mm_storel_epi64((__m128i*) (oq + b * 32 + 24), pack8(s3));
            }
        }
    }
#else
    for (size_t r = 0; r < nrows; ++r) {
        const size_t ro = r * row_bytes;
        for (int c = 0; c < nc; ++c) {
            const size_t co = ro + (size_t) c * 272;
            int8_t* oq = reinterpret_cast<int8_t*>(out + co);
            uint16_t* od = reinterpret_cast<uint16_t*>(out + co + 256);
            for (int b = 0; b < 8; ++b) {
                float s[32] = {};
                for (int g = 0; g < G; ++g) {
                    const uint8_t* p = part[g] + co;
                    const int8_t* pq = reinterpret_cast<const int8_t*>(p + (size_t) b * 32);
                    const float sc = _cvtsh_ss(reinterpret_cast<const uint16_t*>(p + 256)[b]);
                    for (int j = 0; j < 32; ++j) s[j] += pq[j] * sc;
                }
                float am = 0.f;
                for (int j = 0; j < 32; ++j) am = std::fmax(am, std::fabs(s[j]));
                const float inv = am > 0.f ? 127.f / am : 0.f;
                od[b] = _cvtss_sh(am * (1.f / 127.f), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                for (int j = 0; j < 32; ++j) oq[b * 32 + j] = (int8_t) std::lrint(s[j] * inv);
            }
        }
    }
#endif
}

}  // namespace nc
