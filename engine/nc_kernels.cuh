// engine/nc_kernels.cuh - CUDA kernels of tridem-engine (sm_86 first).  Decode-shaped: T rows (consecutive
// tokens of one sequence, T <= MAXT) per call.  Math in float32 on BF16 / MXFP4 weights, as the GGUF stores them.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "nc_experts.hpp"
#include "nc_model.hpp"

namespace nc {

#ifndef NC_MAXT
#define NC_MAXT 16
#endif
constexpr int MAXT = NC_MAXT;   // rows per decode call (MTP verify of every slot / small prefill batches)
// the K/V/indexer caches are a pool of 64-position pages; a slot's logical page i is pt[slot * mp + i].  One sequence's
// rows: slot + pos0 + t; several sequences' rows (parallel decode): per row rpos[t] / rslot[t] (device arrays)
constexpr int KV_PAGE = 64;
// KV pages between a card's cache array (rows of rb bytes, rb % 8 == 0) and a blob: page i of the blob = physical
// page pages[i] of the array.  to_blob: array -> blob, else blob -> array.  The blob may be mapped host memory.
__global__ void k_kv_pages(uint8_t* __restrict__ arr, uint8_t* __restrict__ blob, size_t rb, const int* __restrict__ pages, int to_blob);

#include "nc_banks.cuh"

struct KvMap {
    Banks bank;
    __device__ __forceinline__ const int8_t* idx(size_t p) const {
        return bank.end ? bank.index(p / KV_PAGE)->iq[p % KV_PAGE] : iq8 + p * IDX_D;
    }
    __device__ __forceinline__ const __half* scale(size_t p) const {
        return bank.end ? bank.index(p / KV_PAGE)->id[p % KV_PAGE] : idd + p * (IDX_D / 32);
    }
    __device__ __forceinline__ ValueBlock* values(int p) const {
        return bank.staged ? bank.staged + p / KV_PAGE : bank.data(p / KV_PAGE);
    }
    const int* pt; int mp;
    int slot, pos0;
    const int* rpos; const int* rslot;
    // --kv q8: K, V and indexer keys as int8 with one fp16 scale per 32 values (else the __half buffers)
    int8_t *kq = nullptr, *vq = nullptr, *iq8 = nullptr;
    __half *kd = nullptr, *vd = nullptr, *idd = nullptr;
    __device__ __forceinline__ int pos(int t) const { return rpos ? rpos[t] : pos0 + t; }
    __device__ __forceinline__ int sl(int t) const { return rslot ? rslot[t] : slot; }
    __device__ __forceinline__ size_t phys(int s, int p) const { return (size_t) pt[(size_t) s * mp + (p >> 6)] * KV_PAGE + (p & (KV_PAGE - 1)); }
};

__device__ __forceinline__ float bf2f(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// block-wide sum, any blockDim multiple of 32 up to 1024; red has 32 floats
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : 0.f;
    return warp_sum(v);
}
__device__ __forceinline__ float relu2c(float x) {
    x = RELU_CLAMP * tanhf(x / RELU_CLAMP);
    x = fmaxf(x, 0.f);
    return x * x;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 20.f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float e8m0_gpu(uint8_t e) {   // 2^(e-128): the MXFP4 block scale x 0.5 (kvalues are 2x E2M1)
    return e < 2 ? __uint_as_float(0x00200000u << e) : __uint_as_float((uint32_t) (e - 1) << 23);
}
__constant__ float c_kv_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// ---------------------------------------------------------------------------------------------------------------- GEMV
// y[t][n] (+)= sum_k W[n][k] x[t][k] for n < N, t < T.  W row-major bf16 (ldw elements), K % 8 == 0, x 16-byte aligned.
// One warp per row.  ACC: add to y instead of storing.
template <int T, bool ACC>
__global__ void k_gemv_bf16(const uint16_t* __restrict__ W, int ldw, const float* __restrict__ x, int ldx,
                            float* __restrict__ y, int ldy, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (n >= N) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t) n * ldw);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int k8 = lane; k8 < (K >> 3); k8 += 32) {
        const uint4 wv = __ldg(w4 + k8);
        float wf[8];
        wf[0] = bf2f(wv.x & 0xFFFFu); wf[1] = bf2f(wv.x >> 16);
        wf[2] = bf2f(wv.y & 0xFFFFu); wf[3] = bf2f(wv.y >> 16);
        wf[4] = bf2f(wv.z & 0xFFFFu); wf[5] = bf2f(wv.z >> 16);
        wf[6] = bf2f(wv.w & 0xFFFFu); wf[7] = bf2f(wv.w >> 16);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * ldx + (k8 << 3));
            const float4 a = xp[0], b = xp[1];
            acc[t] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y + wf[6] * b.z + wf[7] * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) {
            if (ACC) y[(size_t) t * ldy + n] += s; else y[(size_t) t * ldy + n] = s;
        }
    }
}

// Q8_0 split in two arrays: int8 rows (ldw elements, 16-byte aligned rows) and an fp16 scale per 32 (ldw / 32 per row).
// One warp per row, 16 weights per lane step.  K % 16 == 0.
template <int T, bool ACC>
__global__ void k_gemv_q8(const int8_t* __restrict__ W, const __half* __restrict__ D, int ldw, const float* __restrict__ x, int ldx,
                          float* __restrict__ y, int ldy, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (n >= N) return;
    const int4* w16 = reinterpret_cast<const int4*>(W + (size_t) n * ldw);
    const __half* d = D + (size_t) n * (ldw >> 5);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int c = lane; c < (K >> 4); c += 32) {
        const int4 wv = __ldg(w16 + c);
        const float sc = __half2float(__ldg(d + (c >> 1)));
        const int ww[4] = {wv.x, wv.y, wv.z, wv.w};
        float wf[16];
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int b = 0; b < 4; ++b) wf[4 * k + b] = (float) (int8_t) (ww[k] >> (8 * b));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * ldx + (c << 4));
            const float4 a = xp[0], b = xp[1], e = xp[2], f = xp[3];
            const float s = wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y + wf[6] * b.z + wf[7] * b.w +
                            wf[8] * e.x + wf[9] * e.y + wf[10] * e.z + wf[11] * e.w + wf[12] * f.x + wf[13] * f.y + wf[14] * f.z + wf[15] * f.w;
            acc[t] += sc * s;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) {
            if (ACC) y[(size_t) t * ldy + n] += s; else y[(size_t) t * ldy + n] = s;
        }
    }
}

// Q8_0 x up to 8 rows on the tensor cores: y[t][n] (+)= sum_k (q[n][k] * d[n][k/32]) x[t][k].  A block of 4 warps owns 16
// rows and splits K four ways; each warp step reads 64 columns of its 16 rows (lane: row g / g+8, bytes 16c..16c+15) and
// runs 4 mma m16n8k16 (f16 in, f32 accumulate).  The weights are dequantized to f16 (q * d, the scale folded in) and x is
// converted to f16; the k order inside a step is permuted the same way for both operands.  K % 32 == 0.
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void mma_16816(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_s8_16832(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool pred) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p cp.async.cg.shared.global [%0], [%1], 16;\n @!p st.shared.v4.u32 [%0], {0,0,0,0};\n}\n"
                 :: "r"(sa), "l"(gmem), "r"((int) pred));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// Quantize float rows [T][K] (K % 32 == 0) to Q8_0 (int8[T][K], float scale[T][K/32]). 1 warp per 32-value block.
__global__ void k_quant_x_q8(const float* __restrict__ x, int ldx, int8_t* __restrict__ q, float* __restrict__ d, int T, int K) {
    const int nb = K >> 5;
    const int bi = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (bi >= T * nb) return;
    const int t = bi / nb, b = bi - t * nb, lane = threadIdx.x & 31;
    const float v = x[(size_t) t * ldx + (b << 5) + lane];
    const float m = warp_max(fabsf(v));
    q[(size_t) t * K + (b << 5) + lane] = m > 0.f ? (int8_t) __float2int_rn(v * (127.f / m)) : (int8_t) 0;
    if (lane == 0) d[bi] = m * (1.f / 127.f);
}

// Fast sm_86 dp4a Q8_0 x Q8_0 GEMV with WPR split-K + optional fused RELU2C (+ optional output Q8_0 quant!).
// Each warp loads 32 bytes (2 int4) per step = 1 exact Q8_0 block (zero redundant scale loads).
template <int T, bool ACC, bool RELU2C, int WP, int WPR, bool NT = true>
__global__ void __launch_bounds__(WP * 32) k_gemv_q8_i8(const int8_t* __restrict__ W, const __half* __restrict__ D, int ldw,
                                                        const int8_t* __restrict__ Xq, const float* __restrict__ Xd,
                                                        float* __restrict__ y, int ldy, int N, int K) {
    constexpr int RPB = WP / WPR;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, lr = warp / WPR, lw = warp % WPR;
    const int n = blockIdx.x * RPB + lr;
    if (n >= N) return;
    const int nbk = K >> 5;
    const int4* w16 = reinterpret_cast<const int4*>(W + (size_t) n * ldw);
    const __half* d = D + (size_t) n * nbk;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int b = lane + lw * 32; b < nbk; b += 32 * WPR) {
        const int4 w0 = NT ? __ldcs(w16 + 2 * b) : __ldg(w16 + 2 * b);
        const int4 w1 = NT ? __ldcs(w16 + 2 * b + 1) : __ldg(w16 + 2 * b + 1);
        const float sc = __half2float(__ldg(d + b));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4* xp = reinterpret_cast<const int4*>(Xq + (size_t) t * K + (b << 5));
            const int4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            int s = 0;
            s = __dp4a(w0.x, x0.x, s); s = __dp4a(w0.y, x0.y, s); s = __dp4a(w0.z, x0.z, s); s = __dp4a(w0.w, x0.w, s);
            s = __dp4a(w1.x, x1.x, s); s = __dp4a(w1.y, x1.y, s); s = __dp4a(w1.z, x1.z, s); s = __dp4a(w1.w, x1.w, s);
            acc[t] += (float) s * (sc * __ldg(Xd + (size_t) t * nbk + b));
        }
    }
    if constexpr (WPR == 1) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                if constexpr (RELU2C) s = relu2c(s);
                if constexpr (ACC) y[(size_t) t * ldy + n] += s;
                else y[(size_t) t * ldy + n] = s;
            }
        }
    } else {
        __shared__ float sm[RPB][WPR][T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) sm[lr][lw][t] = s;
        }
        __syncthreads();
        if (lw == 0 && lane < T) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < WPR; ++w) s += sm[lr][w][lane];
            if constexpr (RELU2C) s = relu2c(s);
            if constexpr (ACC) y[(size_t) lane * ldy + n] += s;
            else y[(size_t) lane * ldy + n] = s;
        }
    }
}

// ---- packed dense matrices (nc_dense.hpp): rows in up to six ranges, each with its own number format
constexpr int DSEG_MAX = 6;
struct DSeg { int r0, r1, fmt; const uint8_t *w, *s; };            // rows [r0, r1); their codes and scales
struct DSegs { DSeg s[DSEG_MAX]; int n; };
constexpr uint32_t SUB32 = 0x20202020u, HB8 = 0x80808080u;
__device__ __forceinline__ uint32_t six_signed(uint32_t q) { return ((q | HB8) - SUB32) ^ HB8; }   // four bytes 0..63 -> -32..31
// word k (values 4 k .. 4 k + 3) of a block: lo = its nibble word k % 4, h0 / h1 = its high bits
template <int F> __device__ __forceinline__ uint32_t dense_word(uint32_t lo, uint32_t h0, uint32_t h1, int k) {
    uint32_t q = (k < 4 ? lo : lo >> 4) & 0x0F0F0F0Fu;
    if constexpr (F == 5) q |= ((h0 >> k) & 0x01010101u) << 4;
    if constexpr (F == 6) q = six_signed(q | ((k < 4 ? h0 >> (2 * k) : h1 >> (2 * (k - 4))) & 0x03030303u) << 4);
    return q;
}
// one row's part of the product for blocks b0, b0 + step, .. (one block per lane)
template <int F, int T> __device__ __forceinline__ void dense_row(const DSeg& g, int r, int K, const int8_t* __restrict__ Xq, const float* __restrict__ Xd,
                                                                  int b0, int step, float (&acc)[T]) {
    const int nbk = K >> 5;
    if constexpr (F == 0) {
        const int4* w16 = reinterpret_cast<const int4*>(g.w + (size_t) r * K); const __half* d = reinterpret_cast<const __half*>(g.s) + (size_t) r * nbk;
        for (int b = b0; b < nbk; b += step) {
            const int4 w0 = __ldcs(w16 + 2 * b), w1 = __ldcs(w16 + 2 * b + 1);
            const float sc = __half2float(__ldg(d + b));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int4* xp = reinterpret_cast<const int4*>(Xq + (size_t) t * K + (b << 5));
                const int4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                int s = 0;
                s = __dp4a(w0.x, x0.x, s); s = __dp4a(w0.y, x0.y, s); s = __dp4a(w0.z, x0.z, s); s = __dp4a(w0.w, x0.w, s);
                s = __dp4a(w1.x, x1.x, s); s = __dp4a(w1.y, x1.y, s); s = __dp4a(w1.z, x1.z, s); s = __dp4a(w1.w, x1.w, s);
                acc[t] += (float) s * (sc * __ldg(Xd + (size_t) t * nbk + b));
            }
        }
    } else {
        constexpr int HB = F == 5 ? 4 : F == 6 ? 8 : 0;
        const uint8_t* wr = g.w + (size_t) r * nbk * (16 + HB); const uint8_t* hr = wr + (size_t) nbk * 16;
        const uint8_t* sr = g.s + (size_t) r * (nbk * 2 + (nbk >> 3) * 4); const uint8_t* dr = sr + (size_t) nbk * 2;
        for (int b = b0; b < nbk; b += step) {
            const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(wr) + b);
            uint32_t h0 = 0, h1 = 0;
            if constexpr (F == 5) h0 = __ldcs(reinterpret_cast<const uint32_t*>(hr) + b);
            if constexpr (F == 6) { const uint2 h = __ldcs(reinterpret_cast<const uint2*>(hr) + b); h0 = h.x; h1 = h.y; }
            const uint16_t sm = __ldg(reinterpret_cast<const uint16_t*>(sr) + b);
            const float2 d2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(dr) + (b >> 3)));
            const uint32_t wd[4] = {lo.x, lo.y, lo.z, lo.w};
            uint32_t q[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = dense_word<F>(wd[k & 3], h0, h1, k);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const uint4* xp = reinterpret_cast<const uint4*>(Xq + (size_t) t * K + (b << 5));
                const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                const uint32_t xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                int s0 = 0, s1 = 0;
                float v;
                if constexpr (F == 6) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) { s0 = __dp4a((int) q[k], (int) xv[k], s0); s1 = __dp4a((int) q[4 + k], (int) xv[4 + k], s1); }
                    v = d2.x * (float) (s0 * (int) (int8_t) (sm & 255) + s1 * (int) (int8_t) (sm >> 8));
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) { s0 = __dp4a((int) q[k], (int) xv[k], s0); s1 = __dp4a(0x01010101, (int) xv[k], s1); }
                    v = d2.x * (float) (s0 * (int) (sm & 255)) - d2.y * (float) (s1 * (int) (sm >> 8));
                }
                acc[t] += v * __ldg(Xd + (size_t) t * nbk + b);
            }
        }
    }
}
__device__ __forceinline__ int seg_of(const DSegs& W, int n) { int g = 0; while (g + 1 < W.n && n >= W.s[g].r1) ++g; return g; }
// like k_gemv_q8_i8 with 2 rows a block and 2 warps a row
template <int T, bool ACC, bool RELU2C>
__global__ void __launch_bounds__(128) k_gemv_packed(const DSegs W, const int8_t* __restrict__ Xq, const float* __restrict__ Xd, float* __restrict__ y, int ldy, int N, int K) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, lr = warp >> 1, lw = warp & 1, n = blockIdx.x * 2 + lr;
    __shared__ float sm[2][2][T];
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    if (n < N) {
        const DSeg& g = W.s[seg_of(W, n)]; const int r = n - g.r0, b0 = lane + lw * 32;
        switch (g.fmt) {
            case 4: dense_row<4, T>(g, r, K, Xq, Xd, b0, 64, acc); break;
            case 5: dense_row<5, T>(g, r, K, Xq, Xd, b0, 64, acc); break;
            case 6: dense_row<6, T>(g, r, K, Xq, Xd, b0, 64, acc); break;
            default: dense_row<0, T>(g, r, K, Xq, Xd, b0, 64, acc);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) { const float s = warp_sum(acc[t]); if (lane == 0) sm[lr][lw][t] = s; }
    __syncthreads();
    if (lw == 0 && lane < T && n < N) {
        float s = sm[lr][0][lane] + sm[lr][1][lane];
        if constexpr (RELU2C) s = relu2c(s);
        if constexpr (ACC) y[(size_t) lane * ldy + n] += s; else y[(size_t) lane * ldy + n] = s;
    }
}
// 2 to 8 rows of x on the tensor cores: 16 matrix rows a block, 4 warps share K, a warp takes two neighbouring blocks of 32 per step (32 bytes of nibbles)
template <int F> __device__ __forceinline__ void dense_mma(const DSeg& g, int ra, int rb, bool v0, bool v1, int K, int T, int w, int c, int gx,
                                                           const int8_t* __restrict__ Xq, const float* __restrict__ Xd, float (&acc)[4]) {
    const int nbk = K >> 5; constexpr int HB = F == 5 ? 4 : F == 6 ? 8 : 0;
    const size_t cr = F == 0 ? (size_t) K : (size_t) nbk * (16 + HB), sr = F == 0 ? (size_t) nbk * 2 : (size_t) (nbk * 2 + (nbk >> 3) * 4);
    const uint8_t *wr[2] = {g.w + (size_t) ra * cr, g.w + (size_t) rb * cr}, *sp[2] = {g.s + (size_t) ra * sr, g.s + (size_t) rb * sr};
    const bool ok[2] = {v0, v1}, vx = gx < T;
    const int8_t* xr = Xq + (size_t) (vx ? gx : 0) * K;
    const int t0 = 2 * c, t1 = 2 * c + 1;
    const float *xd0 = Xd + (size_t) (t0 < T ? t0 : 0) * nbk, *xd1 = Xd + (size_t) (t1 < T ? t1 : 0) * nbk;
    for (int bb = 2 * w; bb < nbk; bb += 8)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int b = bb + e;
            if (b >= nbk) break;
            uint32_t a[4] = {0, 0, 0, 0}, bv[2] = {0, 0};
            float sc[2] = {0.f, 0.f}, sc1[2] = {0.f, 0.f};        // the scale (6 bits: of values 0-15) and the minimum (6 bits: the scale of values 16-31)
#pragma unroll
            for (int i = 0; i < 2; ++i) if (ok[i]) {
                if constexpr (F == 0) {
                    a[i] = __ldcs(reinterpret_cast<const uint32_t*>(wr[i] + b * 32 + 4 * c)); a[2 + i] = __ldcs(reinterpret_cast<const uint32_t*>(wr[i] + b * 32 + 16 + 4 * c));
                    sc[i] = __half2float(__ldg(reinterpret_cast<const __half*>(sp[i]) + b));
                } else {
                    const uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(wr[i] + b * 16 + 4 * c));
                    uint32_t h0 = 0, h1 = 0;
                    if constexpr (F == 5) h0 = __ldg(reinterpret_cast<const uint32_t*>(wr[i] + (size_t) nbk * 16) + b);
                    if constexpr (F == 6) { const uint2 h = __ldg(reinterpret_cast<const uint2*>(wr[i] + (size_t) nbk * 16) + b); h0 = h.x; h1 = h.y; }
                    a[i] = dense_word<F>(lo, h0, h1, c); a[2 + i] = dense_word<F>(lo, h0, h1, 4 + c);
                    const uint16_t sm = __ldg(reinterpret_cast<const uint16_t*>(sp[i]) + b);
                    const float2 d2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp[i] + (size_t) nbk * 2) + (b >> 3)));
                    if constexpr (F == 6) { sc[i] = d2.x * (float) (int) (int8_t) (sm & 255); sc1[i] = d2.x * (float) (int) (int8_t) (sm >> 8); }
                    else { sc[i] = d2.x * (float) (sm & 255); sc1[i] = d2.y * (float) (sm >> 8); }
                }
            }
            if (vx) { bv[0] = *reinterpret_cast<const uint32_t*>(xr + (b << 5) + 4 * c); bv[1] = *reinterpret_cast<const uint32_t*>(xr + (b << 5) + 16 + 4 * c); }
            const float dx0 = t0 < T ? __ldg(xd0 + b) : 0.f, dx1 = t1 < T ? __ldg(xd1 + b) : 0.f;
            int id[4] = {0, 0, 0, 0};
            if constexpr (F == 6) {                                // the two halves have scales of their own
                int ie[4] = {0, 0, 0, 0};
                const uint32_t a0[4] = {a[0], a[1], 0, 0}, a1[4] = {0, 0, a[2], a[3]};
                mma_s8_16832(id, a0, bv); mma_s8_16832(ie, a1, bv);
                acc[0] += ((float) id[0] * sc[0] + (float) ie[0] * sc1[0]) * dx0; acc[1] += ((float) id[1] * sc[0] + (float) ie[1] * sc1[0]) * dx1;
                acc[2] += ((float) id[2] * sc[1] + (float) ie[2] * sc1[1]) * dx0; acc[3] += ((float) id[3] * sc[1] + (float) ie[3] * sc1[1]) * dx1;
            } else {
                mma_s8_16832(id, a, bv);
                if constexpr (F == 0) {
                    acc[0] += (float) id[0] * (sc[0] * dx0); acc[1] += (float) id[1] * (sc[0] * dx1); acc[2] += (float) id[2] * (sc[1] * dx0); acc[3] += (float) id[3] * (sc[1] * dx1);
                } else {                                           // a matrix of ones gives the sums of x that the minimums need
                    int ix[4] = {0, 0, 0, 0}; const uint32_t one[4] = {0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u};
                    mma_s8_16832(ix, one, bv);
                    acc[0] += ((float) id[0] * sc[0] - (float) ix[0] * sc1[0]) * dx0; acc[1] += ((float) id[1] * sc[0] - (float) ix[1] * sc1[0]) * dx1;
                    acc[2] += ((float) id[2] * sc[1] - (float) ix[2] * sc1[1]) * dx0; acc[3] += ((float) id[3] * sc[1] - (float) ix[3] * sc1[1]) * dx1;
                }
            }
        }
}
template <bool ACC, bool RELU2C>
__global__ void __launch_bounds__(128) k_gemv_packed_mma(const DSegs W, const int8_t* __restrict__ Xq, const float* __restrict__ Xd, float* __restrict__ y, int ldy, int N, int K, int T) {
    // the ranges are cut into blocks of 16 rows each, so a block has one format
    int bi = blockIdx.x, sg = 0;
    while (sg + 1 < W.n && bi >= (min(W.s[sg].r1, N) - W.s[sg].r0 + 15) / 16) { bi -= (min(W.s[sg].r1, N) - W.s[sg].r0 + 15) / 16; ++sg; }
    const DSeg& g = W.s[sg];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gr = lane >> 2, c = lane & 3, rows = min(g.r1, N) - g.r0;
    const int ra = bi * 16 + gr, rb = ra + 8; const bool v0 = ra < rows, v1 = rb < rows;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    switch (g.fmt) {
        case 4: dense_mma<4>(g, v0 ? ra : 0, v1 ? rb : 0, v0, v1, K, T, w, c, gr, Xq, Xd, acc); break;
        case 5: dense_mma<5>(g, v0 ? ra : 0, v1 ? rb : 0, v0, v1, K, T, w, c, gr, Xq, Xd, acc); break;
        case 6: dense_mma<6>(g, v0 ? ra : 0, v1 ? rb : 0, v0, v1, K, T, w, c, gr, Xq, Xd, acc); break;
        default: dense_mma<0>(g, v0 ? ra : 0, v1 ? rb : 0, v0, v1, K, T, w, c, gr, Xq, Xd, acc);
    }
    __shared__ float red[4][32][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) red[w][lane][i] = acc[i];
    __syncthreads();
    if (w == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float s = red[0][lane][i] + red[1][lane][i] + red[2][lane][i] + red[3][lane][i];
            const int t = 2 * c + (i & 1), r = i < 2 ? ra : rb;
            if (t < T && r < rows) {
                if constexpr (RELU2C) s = relu2c(s);
                float* yp = y + (size_t) t * ldy + g.r0 + r;
                if constexpr (ACC) *yp += s; else *yp = s;
            }
        }
    }
}
// a range of packed rows for the prompt path: int8 with one scale per 128 values by step (HALF: fp16 values); one warp per 128 values
template <bool HALF>
__global__ void k_dense_unpack(const DSeg g, int K, int8_t* __restrict__ q8, __half* __restrict__ d8, int ln, __half* __restrict__ h) {
    const int nbk = K >> 5, n4 = nbk >> 2, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, r = i / n4, b4 = i - r * n4;
    if (r >= g.r1 - g.r0) return;
    const int b = b4 * 4 + (lane >> 3), k = lane & 7;
    float v[4];
    if (g.fmt == 0) {
        const uint32_t q = *reinterpret_cast<const uint32_t*>(g.w + (size_t) r * K + b * 32 + 4 * k);
        const float s = __half2float(reinterpret_cast<const __half*>(g.s)[(size_t) r * nbk + b]);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = s * (float) (int) (int8_t) ((q >> (8 * j)) & 255);
    } else {
        const int hb = g.fmt == 5 ? 4 : g.fmt == 6 ? 8 : 0;
        const uint8_t* wr = g.w + (size_t) r * nbk * (16 + hb); const uint8_t* sr = g.s + (size_t) r * (nbk * 2 + (nbk >> 3) * 4);
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(wr + b * 16 + 4 * (k & 3)), *hp = reinterpret_cast<const uint32_t*>(wr + (size_t) nbk * 16);
        const uint32_t q = g.fmt == 4 ? dense_word<4>(lo, 0, 0, k) : g.fmt == 5 ? dense_word<5>(lo, hp[b], 0, k) : dense_word<6>(lo, hp[2 * b], hp[2 * b + 1], k);
        const uint8_t s0 = sr[2 * b], s1 = sr[2 * b + 1]; const __half* d2 = reinterpret_cast<const __half*>(sr + (size_t) nbk * 2) + 2 * (b >> 3);
        const float d = __half2float(d2[0]), sc = g.fmt == 6 ? d * (float) (int) (int8_t) (k < 4 ? s0 : s1) : d * (float) s0, mn = g.fmt == 6 ? 0.f : __half2float(d2[1]) * (float) s1;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sc * (float) (int) (int8_t) ((q >> (8 * j)) & 255) - mn;
    }
    const size_t o = (size_t) (g.r0 + r) * K + (size_t) b4 * 128 + lane * 4;
    if constexpr (HALF) {
#pragma unroll
        for (int j = 0; j < 4; ++j) h[o + j] = __float2half(v[j]);
    } else {
        const float m = warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        __half s = __float2half(m * (1.f / 127.f)); float sf = __half2float(s);
        const float inv = sf > 0.f ? 1.f / sf : 0.f;
        uint32_t p = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) p |= ((uint32_t) max(-127, min(127, __float2int_rn(v[j] * inv))) & 255u) << (8 * j);
        *reinterpret_cast<uint32_t*>(q8 + o) = p;
        if (!lane) d8[(size_t) b4 * ln + g.r0 + r] = s;
    }
}

// Fast sm_86 INT8 Tensor Core GEMV (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) for Q8_0 x Q8_0, T = 2..8!
// 2x Tensor Core throughput vs f16 mma, ZERO pack_h2 dequant per step, exact integer dot per 32-element Q8_0 block.
template <bool ACC, bool RELU2C = false, bool LDCS = false>
__global__ void __launch_bounds__(128) k_gemv_q8_mma_s8(const int8_t* __restrict__ W, const __half* __restrict__ D, int ldw,
                                                        const int8_t* __restrict__ Xq, const float* __restrict__ Xd,
                                                        float* __restrict__ y, int ldy, int N, int K, int T) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    const int n0 = blockIdx.x * 16;
    const int r0 = n0 + g, r1 = n0 + g + 8;
    const bool v0 = r0 < N, v1 = r1 < N;
    const int nbk = K >> 5;
    const int8_t* w0 = W + (size_t) (v0 ? r0 : 0) * ldw;
    const int8_t* w1 = W + (size_t) (v1 ? r1 : 0) * ldw;
    const __half* d0 = D + (size_t) (v0 ? r0 : 0) * nbk;
    const __half* d1 = D + (size_t) (v1 ? r1 : 0) * nbk;
    const bool vx = g < T;
    const int8_t* xr = Xq + (size_t) (vx ? g : 0) * K;
    const float* xdr = Xd + (size_t) (vx ? g : 0) * nbk;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int t0 = 2 * c, t1 = 2 * c + 1;
    const float* xd0 = Xd + (size_t) (t0 < T ? t0 : 0) * nbk;
    const float* xd1 = Xd + (size_t) (t1 < T ? t1 : 0) * nbk;
    for (int b = w; b < nbk; b += 4) {
        const int k = b << 5;
        uint32_t a[4] = {0, 0, 0, 0}, bv[2] = {0, 0};
        float s0 = 0.f, s1 = 0.f;
        if (v0) {
            if constexpr (LDCS) {
                a[0] = __ldcs(reinterpret_cast<const uint32_t*>(w0 + k + 4 * c));
                a[2] = __ldcs(reinterpret_cast<const uint32_t*>(w0 + k + 16 + 4 * c));
            } else {
                a[0] = *reinterpret_cast<const uint32_t*>(w0 + k + 4 * c);
                a[2] = *reinterpret_cast<const uint32_t*>(w0 + k + 16 + 4 * c);
            }
            s0 = __half2float(__ldg(d0 + b));
        }
        if (v1) {
            if constexpr (LDCS) {
                a[1] = __ldcs(reinterpret_cast<const uint32_t*>(w1 + k + 4 * c));
                a[3] = __ldcs(reinterpret_cast<const uint32_t*>(w1 + k + 16 + 4 * c));
            } else {
                a[1] = *reinterpret_cast<const uint32_t*>(w1 + k + 4 * c);
                a[3] = *reinterpret_cast<const uint32_t*>(w1 + k + 16 + 4 * c);
            }
            s1 = __half2float(__ldg(d1 + b));
        }
        if (vx) {
            bv[0] = *reinterpret_cast<const uint32_t*>(xr + k + 4 * c);
            bv[1] = *reinterpret_cast<const uint32_t*>(xr + k + 16 + 4 * c);
        }
        int id[4] = {0, 0, 0, 0};
        mma_s8_16832(id, a, bv);
        const float dx0 = t0 < T ? __ldg(xd0 + b) : 0.f;
        const float dx1 = t1 < T ? __ldg(xd1 + b) : 0.f;
        acc[0] += (float) id[0] * (s0 * dx0);
        acc[1] += (float) id[1] * (s0 * dx1);
        acc[2] += (float) id[2] * (s1 * dx0);
        acc[3] += (float) id[3] * (s1 * dx1);
    }
    (void) xdr;
    __shared__ float red[4][32][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) red[w][lane][i] = acc[i];
    __syncthreads();
    if (w == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float s = red[0][lane][i] + red[1][lane][i] + red[2][lane][i] + red[3][lane][i];
            const int t = 2 * c + (i & 1), r = (i < 2) ? r0 : r1;
            if (t < T && r < N) {
                if constexpr (RELU2C) s = relu2c(s);
                float* yp = y + (size_t) t * ldy + r;
                if constexpr (ACC) *yp += s; else *yp = s;
            }
        }
    }
}

template <int T, int WP, int WPR>
__global__ void __launch_bounds__(WP * 32) k_gemv_f32_wpr(const float* __restrict__ W, int ldw, const float* __restrict__ x, int ldx,
                                                          float* __restrict__ y, int ldy, int N, int K) {
    constexpr int RPB = WP / WPR;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, lr = warp / WPR, lw = warp % WPR;
    const int n = blockIdx.x * RPB + lr;
    if (n >= N) return;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) n * ldw);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int k4 = lane + lw * 32; k4 < (K >> 2); k4 += 32 * WPR) {
        const float4 wv = __ldcs(w4 + k4);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(x + (size_t) t * ldx) + k4);
            acc[t] += wv.x * a.x + wv.y * a.y + wv.z * a.z + wv.w * a.w;
        }
    }
    if constexpr (WPR == 1) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) t * ldy + n] = s;
        }
    } else {
        __shared__ float sm[RPB][WPR][T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) sm[lr][lw][t] = s;
        }
        __syncthreads();
        if (lw == 0 && lane < T) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < WPR; ++w) s += sm[lr][w][lane];
            y[(size_t) lane * ldy + n] = s;
        }
    }
}

// FP16 weight GEMV (used for FP16 router L.router_h): half the bandwidth of k_gemv_f32_wpr
template <int T, int WP = 4, int WPR = 4>
__global__ void __launch_bounds__(WP * 32) k_gemv_f16_wpr(const __half* __restrict__ W, int ldw, const float* __restrict__ x, int ldx,
                                                          float* __restrict__ y, int ldy, int N, int K) {
    constexpr int RPB = WP / WPR;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, lr = warp / WPR, lw = warp % WPR;
    const int n = blockIdx.x * RPB + lr;
    if (n >= N) return;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t) n * ldw);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int k8 = lane + lw * 32; k8 < (K >> 3); k8 += 32 * WPR) {
        const uint4 wv = __ldcs(w8 + k8);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * ldx) + 2 * k8;
            const float4 a0 = __ldg(xp), a1 = __ldg(xp + 1);
            acc[t] += f0.x * a0.x + f0.y * a0.y + f1.x * a0.z + f1.y * a0.w
                    + f2.x * a1.x + f2.y * a1.y + f3.x * a1.z + f3.y * a1.w;
        }
    }
    if constexpr (WPR == 1) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) t * ldy + n] = s;
        }
    } else {
        __shared__ float sm[RPB][WPR][T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) sm[lr][lw][t] = s;
        }
        __syncthreads();
        if (lw == 0 && lane < T) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < WPR; ++w) s += sm[lr][w][lane];
            y[(size_t) lane * ldy + n] = s;
        }
    }
}
template <bool ACC>
__global__ void __launch_bounds__(128) k_gemv_q8_mma(const int8_t* __restrict__ W, const __half* __restrict__ D, int ldw,
                                                     const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int N, int K, int T) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    const int n0 = blockIdx.x * 16;
    const int r0 = n0 + g, r1 = n0 + g + 8;
    const bool v0 = r0 < N, v1 = r1 < N;
    const int8_t* w0 = W + (size_t) (v0 ? r0 : 0) * ldw;
    const int8_t* w1 = W + (size_t) (v1 ? r1 : 0) * ldw;
    const __half* d0 = D + (size_t) (v0 ? r0 : 0) * (ldw >> 5);
    const __half* d1 = D + (size_t) (v1 ? r1 : 0) * (ldw >> 5);
    const bool vx = g < T;
    const float* xr = x + (size_t) (vx ? g : 0) * ldx;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int steps = (K + 63) >> 6;
    for (int st = w; st < steps; st += 4) {
        const int k = st * 64 + c * 16;
        const bool vk = k < K;
        int4 q0 = make_int4(0, 0, 0, 0), q1 = make_int4(0, 0, 0, 0);
        float s0 = 0.f, s1 = 0.f;
        if (vk) {
            if (v0) { q0 = __ldg(reinterpret_cast<const int4*>(w0 + k)); s0 = __half2float(__ldg(d0 + (k >> 5))); }
            if (v1) { q1 = __ldg(reinterpret_cast<const int4*>(w1 + k)); s1 = __half2float(__ldg(d1 + (k >> 5))); }
        }
        float xv[16];
        if (vk && vx) {
            const float4* xp = reinterpret_cast<const float4*>(xr + k);
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float4 v = xp[i]; xv[4 * i] = v.x; xv[4 * i + 1] = v.y; xv[4 * i + 2] = v.z; xv[4 * i + 3] = v.w; }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) xv[i] = 0.f;
        }
        const int a0w[4] = {q0.x, q0.y, q0.z, q0.w}, a1w[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // mma i: this thread's k slots 0..3 = bytes 4i..4i+3 of its 16
            const int u0 = a0w[i], u1 = a1w[i];
            uint32_t a[4], b[2];
            a[0] = pack_h2((float) (int8_t) u0 * s0, (float) (int8_t) (u0 >> 8) * s0);
            a[1] = pack_h2((float) (int8_t) u1 * s1, (float) (int8_t) (u1 >> 8) * s1);
            a[2] = pack_h2((float) (int8_t) (u0 >> 16) * s0, (float) (int8_t) (u0 >> 24) * s0);
            a[3] = pack_h2((float) (int8_t) (u1 >> 16) * s1, (float) (int8_t) (u1 >> 24) * s1);
            b[0] = pack_h2(xv[4 * i], xv[4 * i + 1]);
            b[1] = pack_h2(xv[4 * i + 2], xv[4 * i + 3]);
            mma_16816(acc, a, b);
        }
    }
    // c fragment: acc[0..1] = (row g, tokens 2c, 2c+1), acc[2..3] = (row g + 8, same tokens); reduce the 4 warps
    __shared__ float red[4][32][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) red[w][lane][i] = acc[i];
    __syncthreads();
    if (w == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = red[0][lane][i] + red[1][lane][i] + red[2][lane][i] + red[3][lane][i];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = 2 * c + (i & 1), r = (i < 2) ? r0 : r1;
            if (t < T && r < N) {
                float* yp = y + (size_t) t * ldy + r;
                if (ACC) *yp += acc[i]; else *yp = acc[i];
            }
        }
    }
}

// float32 weights (the router), K % 4 == 0
template <int T>
__global__ void k_gemv_f32(const float* __restrict__ W, int ldw, const float* __restrict__ x, int ldx,
                           float* __restrict__ y, int ldy, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (n >= N) return;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) n * ldw);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int k4 = lane; k4 < (K >> 2); k4 += 32) {
        const float4 wv = __ldg(w4 + k4);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 a = reinterpret_cast<const float4*>(x + (size_t) t * ldx)[k4];
            acc[t] += wv.x * a.x + wv.y * a.y + wv.z * a.z + wv.w * a.w;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) y[(size_t) t * ldy + n] = s;
    }
}

// ---------------------------------------------------------------------------------------------------- hyper-connections
__device__ __forceinline__ void q8_store_vec4(int8_t* __restrict__ xq, float* __restrict__ xd, int t, int N, int i4, float4 o) {
    float am = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float inv = am > 0.f ? 127.f / am : 0.f;
    char4 q4;
    q4.x = (int8_t) __float2int_rn(o.x * inv);
    q4.y = (int8_t) __float2int_rn(o.y * inv);
    q4.z = (int8_t) __float2int_rn(o.z * inv);
    q4.w = (int8_t) __float2int_rn(o.w * inv);
    reinterpret_cast<char4*>(xq + (size_t) t * N)[i4] = q4;
    if ((threadIdx.x & 7) == 0) xd[(size_t) t * (N >> 5) + (i4 >> 3)] = am * (1.f / 127.f);
}

// out[t] = rms(sum_s w[s] S[t][s]) * norm.  S [T][3][N].  One block per row.
__global__ void k_hc_read(const float* __restrict__ S, const float* __restrict__ w3, const float* __restrict__ norm,
                          float* __restrict__ out, int N, float eps, int8_t* __restrict__ xq = nullptr, float* __restrict__ xd = nullptr) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float* s0 = S + (size_t) t * 3 * N;
    const float w0 = w3[0], w1 = w3[1], w2 = w3[2];
    if (N == 3072 && blockDim.x == 256) {
        const float4* p0 = reinterpret_cast<const float4*>(s0);
        const float4* p1 = reinterpret_cast<const float4*>(s0 + N);
        const float4* p2 = reinterpret_cast<const float4*>(s0 + 2 * N);
        const float4* np = reinterpret_cast<const float4*>(norm);
        float4* op = reinterpret_cast<float4*>(out + (size_t) t * N);
        float4 vv[3]; float ss = 0.f;
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int i = threadIdx.x + 256 * u;
            const float4 x = p0[i], y = p1[i], z = p2[i];
            vv[u] = make_float4(w0*x.x+w1*y.x+w2*z.x, w0*x.y+w1*y.y+w2*z.y, w0*x.z+w1*y.z+w2*z.z, w0*x.w+w1*y.w+w2*z.w);
            ss += vv[u].x*vv[u].x + vv[u].y*vv[u].y + vv[u].z*vv[u].z + vv[u].w*vv[u].w;
        }
        ss = block_sum(ss, red);
        const float sc = rsqrtf(ss / (float) N + eps);
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int i = threadIdx.x + 256 * u;
            const float4 n = np[i];
            const float4 o = make_float4(vv[u].x*sc*n.x, vv[u].y*sc*n.y, vv[u].z*sc*n.z, vv[u].w*sc*n.w);
            op[i] = o;
            if (xq) q8_store_vec4(xq, xd, t, N, i, o);
        }
        return;
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = w0 * s0[i] + w1 * s0[N + i] + w2 * s0[2 * N + i];
        out[(size_t) t * N + i] = v;
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float sc = rsqrtf(ss / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) out[(size_t) t * N + i] = out[(size_t) t * N + i] * sc * norm[i];
}

__device__ __forceinline__ float4 load_u4(const float* p, int i) { return reinterpret_cast<const float4*>(p)[i]; }
__device__ __forceinline__ float4 load_u4(const __half* p, int i) {
    const uint2 v = reinterpret_cast<const uint2*>(p)[i];
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
// S[t][m] = sum_k mix[m][k] S[t][k] + w[m] u[t]   (float4 vectorized; N and ldu % 4 == 0)
template <typename U = float>
__global__ void k_hc_write(float* __restrict__ S, const float* __restrict__ mix, const float* __restrict__ w3,
                           const U* __restrict__ u, int ldu, int N, int T) {
    const int N4 = N >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N4 * T) {
        const int t = idx / N4, i4 = idx - t * N4;
        float* s = S + (size_t) t * 3 * N;
        float4* s0 = reinterpret_cast<float4*>(s) + i4;
        float4* s1 = reinterpret_cast<float4*>(s + N) + i4;
        float4* s2 = reinterpret_cast<float4*>(s + 2 * N) + i4;
        const float4 a = *s0, b = *s1, c = *s2;
        const float4 x = load_u4(u + (size_t) t * ldu, i4);
        const float m0=mix[0], m1=mix[1], m2=mix[2], m3=mix[3], m4=mix[4], m5=mix[5], m6=mix[6], m7=mix[7], m8=mix[8];
        const float k0=w3[0], k1=w3[1], k2=w3[2];
        *s0 = make_float4(m0*a.x+m1*b.x+m2*c.x+k0*x.x, m0*a.y+m1*b.y+m2*c.y+k0*x.y, m0*a.z+m1*b.z+m2*c.z+k0*x.z, m0*a.w+m1*b.w+m2*c.w+k0*x.w);
        *s1 = make_float4(m3*a.x+m4*b.x+m5*c.x+k1*x.x, m3*a.y+m4*b.y+m5*c.y+k1*x.y, m3*a.z+m4*b.z+m5*c.z+k1*x.z, m3*a.w+m4*b.w+m5*c.w+k1*x.w);
        *s2 = make_float4(m6*a.x+m7*b.x+m8*c.x+k2*x.x, m6*a.y+m7*b.y+m8*c.y+k2*x.y, m6*a.z+m7*b.z+m8*c.z+k2*x.z, m6*a.w+m7*b.w+m8*c.w+k2*x.w);
    }
}

// Fused double hyper-connection read (reads S once for attn + moe on MoE layers; N == 3072, blockDim == 256)
__global__ void k_hc_read2(const float* __restrict__ S, const float* __restrict__ wa, const float* __restrict__ na, float* __restrict__ oa,
                           const float* __restrict__ wm, const float* __restrict__ nm, float* __restrict__ om, int N, float eps,
                           int8_t* __restrict__ xqa = nullptr, float* __restrict__ xda = nullptr,
                           int8_t* __restrict__ xqm = nullptr, float* __restrict__ xdm = nullptr) {
    __shared__ float red1[32], red2[32];
    const int t = blockIdx.x;
    const float* s0 = S + (size_t) t * 3 * N;
    const float a0 = wa[0], a1 = wa[1], a2 = wa[2];
    const float m0 = wm[0], m1 = wm[1], m2 = wm[2];
    const float4* p0 = reinterpret_cast<const float4*>(s0);
    const float4* p1 = reinterpret_cast<const float4*>(s0 + N);
    const float4* p2 = reinterpret_cast<const float4*>(s0 + 2 * N);
    const float4* nap = reinterpret_cast<const float4*>(na);
    const float4* nmp = reinterpret_cast<const float4*>(nm);
    float4* oap = reinterpret_cast<float4*>(oa + (size_t) t * N);
    float4* omp = reinterpret_cast<float4*>(om + (size_t) t * N);
    float4 va[3], vm[3];
    float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int i = threadIdx.x + 256 * u;
        const float4 x = p0[i], y = p1[i], z = p2[i];
        va[u] = make_float4(a0*x.x+a1*y.x+a2*z.x, a0*x.y+a1*y.y+a2*z.y, a0*x.z+a1*y.z+a2*z.z, a0*x.w+a1*y.w+a2*z.w);
        vm[u] = make_float4(m0*x.x+m1*y.x+m2*z.x, m0*x.y+m1*y.y+m2*z.y, m0*x.z+m1*y.z+m2*z.z, m0*x.w+m1*y.w+m2*z.w);
        s1 += va[u].x*va[u].x + va[u].y*va[u].y + va[u].z*va[u].z + va[u].w*va[u].w;
        s2 += vm[u].x*vm[u].x + vm[u].y*vm[u].y + vm[u].z*vm[u].z + vm[u].w*vm[u].w;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    s1 = warp_sum(s1); s2 = warp_sum(s2);
    if (!lane) { red1[w] = s1; red2[w] = s2; }
    __syncthreads();
    s1 = warp_sum(lane < 8 ? red1[lane] : 0.f);
    s2 = warp_sum(lane < 8 ? red2[lane] : 0.f);
    const float sc1 = rsqrtf(s1 / (float) N + eps);
    const float sc2 = rsqrtf(s2 / (float) N + eps);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int i = threadIdx.x + 256 * u;
        const float4 n1 = nap[i], n2 = nmp[i];
        const float4 o1 = make_float4(va[u].x*sc1*n1.x, va[u].y*sc1*n1.y, va[u].z*sc1*n1.z, va[u].w*sc1*n1.w);
        const float4 o2 = make_float4(vm[u].x*sc2*n2.x, vm[u].y*sc2*n2.y, vm[u].z*sc2*n2.z, vm[u].w*sc2*n2.w);
        oap[i] = o1;
        omp[i] = o2;
        if (xqa) q8_store_vec4(xqa, xda, t, N, i, o1);
        if (xqm) q8_store_vec4(xqm, xdm, t, N, i, o2);
    }
}

// Fused k_hc_write + k_hc_read (N == 3072, blockDim == 256)
__global__ void k_hc_write_read(float* __restrict__ S, const float* __restrict__ mix, const float* __restrict__ ww,
                                const float* __restrict__ u, int ldu,
                                const float* __restrict__ wr, const float* __restrict__ norm,
                                float* __restrict__ out, int N, float eps,
                                int8_t* __restrict__ xq = nullptr, float* __restrict__ xd = nullptr) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    float* s = S + (size_t) t * 3 * N;
    float4* s0p = reinterpret_cast<float4*>(s);
    float4* s1p = reinterpret_cast<float4*>(s + N);
    float4* s2p = reinterpret_cast<float4*>(s + 2 * N);
    const float4* up = reinterpret_cast<const float4*>(u + (size_t) t * ldu);
    const float4* np = reinterpret_cast<const float4*>(norm);
    float4* op = reinterpret_cast<float4*>(out + (size_t) t * N);
    const float m0=mix[0], m1=mix[1], m2=mix[2], m3=mix[3], m4=mix[4], m5=mix[5], m6=mix[6], m7=mix[7], m8=mix[8];
    const float k0=ww[0], k1=ww[1], k2=ww[2], w0=wr[0], w1=wr[1], w2=wr[2];
    float4 vv[3]; float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 256 * j;
        const float4 a = s0p[i], b = s1p[i], c = s2p[i], x = up[i];
        const float4 r0 = make_float4(m0*a.x+m1*b.x+m2*c.x+k0*x.x, m0*a.y+m1*b.y+m2*c.y+k0*x.y, m0*a.z+m1*b.z+m2*c.z+k0*x.z, m0*a.w+m1*b.w+m2*c.w+k0*x.w);
        const float4 r1 = make_float4(m3*a.x+m4*b.x+m5*c.x+k1*x.x, m3*a.y+m4*b.y+m5*c.y+k1*x.y, m3*a.z+m4*b.z+m5*c.z+k1*x.z, m3*a.w+m4*b.w+m5*c.w+k1*x.w);
        const float4 r2 = make_float4(m6*a.x+m7*b.x+m8*c.x+k2*x.x, m6*a.y+m7*b.y+m8*c.y+k2*x.y, m6*a.z+m7*b.z+m8*c.z+k2*x.z, m6*a.w+m7*b.w+m8*c.w+k2*x.w);
        s0p[i] = r0; s1p[i] = r1; s2p[i] = r2;
        const float4 v = make_float4(w0*r0.x+w1*r1.x+w2*r2.x, w0*r0.y+w1*r1.y+w2*r2.y, w0*r0.z+w1*r1.z+w2*r2.z, w0*r0.w+w1*r1.w+w2*r2.w);
        vv[j] = v;
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = block_sum(ss, red);
    const float sc = rsqrtf(ss / (float) N + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 256 * j;
        const float4 n = np[i];
        const float4 o = make_float4(vv[j].x*sc*n.x, vv[j].y*sc*n.y, vv[j].z*sc*n.z, vv[j].w*sc*n.w);
        op[i] = o;
        if (xq) q8_store_vec4(xq, xd, t, N, i, o);
    }
}

// Fused k_hc_write + k_hc_read2 (N == 3072, blockDim == 256)
__global__ void k_hc_write_read2(float* __restrict__ S, const float* __restrict__ mix, const float* __restrict__ ww,
                                 const float* __restrict__ u, int ldu,
                                 const float* __restrict__ wa, const float* __restrict__ na, float* __restrict__ oa,
                                 const float* __restrict__ wm, const float* __restrict__ nm, float* __restrict__ om,
                                 int N, float eps,
                                 int8_t* __restrict__ xqa = nullptr, float* __restrict__ xda = nullptr,
                                 int8_t* __restrict__ xqm = nullptr, float* __restrict__ xdm = nullptr) {
    __shared__ float red1[32], red2[32];
    const int t = blockIdx.x;
    float* s = S + (size_t) t * 3 * N;
    float4* s0p = reinterpret_cast<float4*>(s);
    float4* s1p = reinterpret_cast<float4*>(s + N);
    float4* s2p = reinterpret_cast<float4*>(s + 2 * N);
    const float4* up = reinterpret_cast<const float4*>(u + (size_t) t * ldu);
    const float4* nap = reinterpret_cast<const float4*>(na);
    const float4* nmp = reinterpret_cast<const float4*>(nm);
    float4* oap = reinterpret_cast<float4*>(oa + (size_t) t * N);
    float4* omp = reinterpret_cast<float4*>(om + (size_t) t * N);
    const float m0=mix[0], m1=mix[1], m2=mix[2], m3=mix[3], m4=mix[4], m5=mix[5], m6=mix[6], m7=mix[7], m8=mix[8];
    const float k0=ww[0], k1=ww[1], k2=ww[2], a0=wa[0], a1=wa[1], a2=wa[2], q0=wm[0], q1=wm[1], q2=wm[2];
    float4 va[3], vm[3]; float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 256 * j;
        const float4 a = s0p[i], b = s1p[i], c = s2p[i], x = up[i];
        const float4 r0 = make_float4(m0*a.x+m1*b.x+m2*c.x+k0*x.x, m0*a.y+m1*b.y+m2*c.y+k0*x.y, m0*a.z+m1*b.z+m2*c.z+k0*x.z, m0*a.w+m1*b.w+m2*c.w+k0*x.w);
        const float4 r1 = make_float4(m3*a.x+m4*b.x+m5*c.x+k1*x.x, m3*a.y+m4*b.y+m5*c.y+k1*x.y, m3*a.z+m4*b.z+m5*c.z+k1*x.z, m3*a.w+m4*b.w+m5*c.w+k1*x.w);
        const float4 r2 = make_float4(m6*a.x+m7*b.x+m8*c.x+k2*x.x, m6*a.y+m7*b.y+m8*c.y+k2*x.y, m6*a.z+m7*b.z+m8*c.z+k2*x.z, m6*a.w+m7*b.w+m8*c.w+k2*x.w);
        s0p[i] = r0; s1p[i] = r1; s2p[i] = r2;
        va[j] = make_float4(a0*r0.x+a1*r1.x+a2*r2.x, a0*r0.y+a1*r1.y+a2*r2.y, a0*r0.z+a1*r1.z+a2*r2.z, a0*r0.w+a1*r1.w+a2*r2.w);
        vm[j] = make_float4(q0*r0.x+q1*r1.x+q2*r2.x, q0*r0.y+q1*r1.y+q2*r2.y, q0*r0.z+q1*r1.z+q2*r2.z, q0*r0.w+q1*r1.w+q2*r2.w);
        s1 += va[j].x*va[j].x + va[j].y*va[j].y + va[j].z*va[j].z + va[j].w*va[j].w;
        s2 += vm[j].x*vm[j].x + vm[j].y*vm[j].y + vm[j].z*vm[j].z + vm[j].w*vm[j].w;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    s1 = warp_sum(s1); s2 = warp_sum(s2);
    if (!lane) { red1[w] = s1; red2[w] = s2; }
    __syncthreads();
    s1 = warp_sum(lane < 8 ? red1[lane] : 0.f);
    s2 = warp_sum(lane < 8 ? red2[lane] : 0.f);
    const float sc1 = rsqrtf(s1 / (float) N + eps), sc2 = rsqrtf(s2 / (float) N + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 256 * j;
        const float4 n1 = nap[i], n2 = nmp[i];
        const float4 o1 = make_float4(va[j].x*sc1*n1.x, va[j].y*sc1*n1.y, va[j].z*sc1*n1.z, va[j].w*sc1*n1.w);
        const float4 o2 = make_float4(vm[j].x*sc2*n2.x, vm[j].y*sc2*n2.y, vm[j].z*sc2*n2.z, vm[j].w*sc2*n2.w);
        oap[i] = o1;
        omp[i] = o2;
        if (xqa) q8_store_vec4(xqa, xda, t, N, i, o1);
        if (xqm) q8_store_vec4(xqm, xdm, t, N, i, o2);
    }
}

// S[t][s] = embedding row of token t (from a float row buffer)
__global__ void k_streams_init(float* __restrict__ S, const float* __restrict__ x, int N, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * T) return;
    const int t = idx / N, i = idx - t * N;
    const float v = x[idx];
    float* s = S + (size_t) t * 3 * N;
    s[i] = v; s[N + i] = v; s[2 * N + i] = v;
}

// out = rms(x) * w (rows of length N), one block per row; in place allowed
__global__ void k_rms_rows(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int N, float eps) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * N;
    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, red);
    const float sc = rsqrtf(ss / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) out[(size_t) blockIdx.x * N + i] = xr[i] * sc * (w ? w[i] : 1.f);
}

// out = rms(x) * w with row strides (x rows ldx apart, out rows N apart)
__global__ void k_rms_rows_strided(const float* __restrict__ x, int ldx, const float* __restrict__ w, float* __restrict__ out, int N, float eps,
                                   int8_t* __restrict__ xq = nullptr, float* __restrict__ xd = nullptr) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float* xr = x + (size_t) t * ldx;
    if (N == 768 && blockDim.x == 256 && (ldx & 3) == 0) {
        const float4* xp = reinterpret_cast<const float4*>(xr);
        const float4* wp = reinterpret_cast<const float4*>(w);
        float4* op = reinterpret_cast<float4*>(out + (size_t) t * N);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        float ss = 0.f;
        if (threadIdx.x < 192) {
            v = xp[threadIdx.x];
            ss = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
        ss = block_sum(ss, red);
        const float sc = rsqrtf(ss / (float) N + eps);
        if (threadIdx.x < 192) {
            const float4 n = wp[threadIdx.x];
            const float4 o = make_float4(v.x*sc*n.x, v.y*sc*n.y, v.z*sc*n.z, v.w*sc*n.w);
            op[threadIdx.x] = o;
            if (xq) q8_store_vec4(xq, xd, t, N, threadIdx.x, o);
        }
        return;
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, red);
    const float sc = rsqrtf(ss / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) out[(size_t) t * N + i] = xr[i] * sc * w[i];
}

// LayerNorm with weight and bias, one block per row
__global__ void k_ln_rows(const float* __restrict__ x, int ldx, const float* __restrict__ w, const float* __restrict__ b,
                          float* __restrict__ out, int ldo, int N, float eps,
                          int8_t* __restrict__ xq = nullptr, float* __restrict__ xd = nullptr) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float* xr = x + (size_t) t * ldx;
    if (N == 3072 && ldo == 3072 && blockDim.x == 256 && (ldx & 3) == 0) {
        const float4* xp = reinterpret_cast<const float4*>(xr);
        const float4* wp = reinterpret_cast<const float4*>(w);
        const float4* bp = reinterpret_cast<const float4*>(b);
        float4* op = reinterpret_cast<float4*>(out + (size_t) t * ldo);
        float4 vv[3]; float s = 0.f;
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 a = xp[threadIdx.x + 256 * u];
            vv[u] = a; s += a.x + a.y + a.z + a.w;
        }
        const float mu = block_sum(s, red) / (float) N;
        float v = 0.f;
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float d0 = vv[u].x - mu, d1 = vv[u].y - mu, d2 = vv[u].z - mu, d3 = vv[u].w - mu;
            v += d0*d0 + d1*d1 + d2*d2 + d3*d3;
        }
        const float sc = rsqrtf(block_sum(v, red) / (float) N + eps);
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int i = threadIdx.x + 256 * u;
            const float4 n = wp[i], bi = bp[i];
            const float4 o = make_float4((vv[u].x-mu)*sc*n.x+bi.x, (vv[u].y-mu)*sc*n.y+bi.y, (vv[u].z-mu)*sc*n.z+bi.z, (vv[u].w-mu)*sc*n.w+bi.w);
            op[i] = o;
            if (xq) q8_store_vec4(xq, xd, t, N, i, o);
        }
        return;
    }
    float s = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) s += xr[i];
    const float mu = block_sum(s, red) / N;
    float v = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) { const float d = xr[i] - mu; v += d * d; }
    const float sc = rsqrtf(block_sum(v, red) / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) out[(size_t) t * ldo + i] = (xr[i] - mu) * sc * w[i] + b[i];
}

// x = relu2c(x) elementwise over rows of a strided buffer
__global__ void k_relu2c(float* __restrict__ x, int ld, int N, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * T) return;
    const int t = idx / N, i = idx - t * N;
    x[(size_t) t * ld + i] = relu2c(x[(size_t) t * ld + i]);
}

// ------------------------------------------------------------------------------------------------------------- routing
// per row: probs = sigmoid(logits), choose the top 10 of probs + bias, weights = probs / sum * 3.16
// Fast 1-warp register-only routing (N_EXPERT == 512: 16 experts/lane, ZERO __syncthreads(), ZERO shared memory!)
__global__ void __launch_bounds__(32) k_route_fast(const float* __restrict__ logits, const float* __restrict__ bias,
                                                     int* __restrict__ ids, float* __restrict__ wts) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float* lr = logits + (size_t) t * N_EXPERT;
    float pr[16], sel[16];
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        const int e = lane + u * 32;
        const float p = sigmoidf_(lr[e]);
        pr[u] = p;
        sel[u] = p + bias[e];
    }
    int chosen_i[N_USED]; float chosen_p[N_USED];
#pragma unroll
    for (int k = 0; k < N_USED; ++k) {
        float lv = sel[0]; int li = lane;
#pragma unroll
        for (int u = 1; u < 16; ++u) {
            const int e = lane + u * 32;
            if (sel[u] > lv || (sel[u] == lv && e < li)) { lv = sel[u]; li = e; }
        }
        float gv = lv; int gi = li;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, gv, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, gi, o);
            if (v2 > gv || (v2 == gv && i2 < gi)) { gv = v2; gi = i2; }
        }
        float wp = 0.f;
#pragma unroll
        for (int u = 0; u < 16; ++u) if (lane + u * 32 == gi) { wp = pr[u]; sel[u] = -INFINITY; }
        wp = __shfl_sync(0xffffffffu, wp, gi & 31);
        chosen_i[k] = gi; chosen_p[k] = wp;
    }
    if (lane == 0) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < N_USED; ++k) s += chosen_p[k];
        s = fmaxf(s, 6.103515625e-5f);
        const float inv = EXP_SCALE / s;
#pragma unroll
        for (int k = 0; k < N_USED; ++k) {
            ids[t * N_USED + k] = chosen_i[k];
            wts[t * N_USED + k] = chosen_p[k] * inv;
        }
    }
}

__global__ void __launch_bounds__(256) k_route_publish(const float* __restrict__ logits, const float* __restrict__ bias,
                                                       const float* __restrict__ latent, int T,
                                                       int* __restrict__ ids, float* __restrict__ wts,
                                                       int* __restrict__ h_ids, float* __restrict__ h_wts, float* __restrict__ h_lat,
                                                       volatile uint32_t* h_flag, uint32_t epoch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (warp < T) {
        const float* lr = logits + (size_t) warp * N_EXPERT;
        float pr[16], sel[16];
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int e = lane + u * 32;
            const float p = sigmoidf_(lr[e]);
            pr[u] = p;
            sel[u] = p + bias[e];
        }
        int chosen_i[N_USED]; float chosen_p[N_USED];
#pragma unroll
        for (int k = 0; k < N_USED; ++k) {
            float lv = sel[0]; int li = lane;
#pragma unroll
            for (int u = 1; u < 16; ++u) {
                const int e = lane + u * 32;
                if (sel[u] > lv || (sel[u] == lv && e < li)) { lv = sel[u]; li = e; }
            }
            float gv = lv; int gi = li;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, gv, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, gi, o);
                if (v2 > gv || (v2 == gv && i2 < gi)) { gv = v2; gi = i2; }
            }
            float wp = 0.f;
#pragma unroll
            for (int u = 0; u < 16; ++u) if (lane + u * 32 == gi) { wp = pr[u]; sel[u] = -INFINITY; }
            wp = __shfl_sync(0xffffffffu, wp, gi & 31);
            chosen_i[k] = gi; chosen_p[k] = wp;
        }
        if (lane == 0) {
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < N_USED; ++k) s += chosen_p[k];
            s = fmaxf(s, 6.103515625e-5f);
            const float inv = EXP_SCALE / s;
#pragma unroll
            for (int k = 0; k < N_USED; ++k) {
                const int idx = warp * N_USED + k;
                const float ww = chosen_p[k] * inv;
                ids[idx] = chosen_i[k]; wts[idx] = ww;
                h_ids[idx] = chosen_i[k]; h_wts[idx] = ww;
            }
        }
    }
    const int n4 = (T * LATENT) >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(latent);
    float4* dst4 = reinterpret_cast<float4*>(h_lat);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *h_flag = epoch;
}

__global__ void k_route(const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
                        float* __restrict__ wts) {
    __shared__ float sel[N_EXPERT];
    __shared__ float pr[N_EXPERT];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int chosen[N_USED];
    const int t = blockIdx.x, e = threadIdx.x;   // blockDim = 512
    const float p = sigmoidf_(logits[(size_t) t * N_EXPERT + e]);
    pr[e] = p;
    sel[e] = p + bias[e];
    __syncthreads();
    for (int k = 0; k < N_USED; ++k) {
        float v = sel[e]; int i = e;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
        }
        if ((e & 31) == 0) { bv[e >> 5] = v; bi[e >> 5] = i; }
        __syncthreads();
        if (e == 0) {
            float best = bv[0]; int bidx = bi[0];
            for (int w = 1; w < N_EXPERT / 32; ++w)
                if (bv[w] > best || (bv[w] == best && bi[w] < bidx)) { best = bv[w]; bidx = bi[w]; }
            chosen[k] = bidx;
            sel[bidx] = -INFINITY;
        }
        __syncthreads();
    }
    if (e == 0) {
        float s = 0.f;
        for (int k = 0; k < N_USED; ++k) s += pr[chosen[k]];
        s = fmaxf(s, 6.103515625e-5f);
        for (int k = 0; k < N_USED; ++k) {
            ids[t * N_USED + k] = chosen[k];
            wts[t * N_USED + k] = pr[chosen[k]] / s * EXP_SCALE;
        }
    }
}

// ------------------------------------------------------------------------------------------------- experts (MXFP4, GPU)
// 8 codes of one 32-bit word -> int8 values: .x the 4 low nibbles (bytes 0..3), .y the 4 high ones (get_int_from_table_16,
// as in llama.cpp's ggml-cuda/vecdotq.cuh, MIT).  The values are nc_experts.hpp's EXP_LEVEL of the format.
constexpr uint32_t lev4(int f, int i) {   // EXP_LEVEL[f][i .. i + 3] as bytes
    return (uint32_t) (uint8_t) EXP_LEVEL[f][i] | (uint32_t) (uint8_t) EXP_LEVEL[f][i + 1] << 8 | (uint32_t) (uint8_t) EXP_LEVEL[f][i + 2] << 16 | (uint32_t) (uint8_t) EXP_LEVEL[f][i + 3] << 24;
}
constexpr bool fmt_signed4(int f) { return f == EF_MXFP4 || f == EF_IQ3XXS || f == EF_IQ3S; }   // bit 3 of a code is the sign
template <int F> struct FmtK {   // a format's constants, computed here because device code cannot call the functions above
    static constexpr float k = EXP_SCALE_K[F];
    static constexpr uint32_t t0 = lev4(F, 0), t1 = lev4(F, 4), t2 = lev4(F, 8), t3 = lev4(F, 12);
    static constexpr bool signed4 = fmt_signed4(F), grid8 = fmt_grid8(F);
    static constexpr size_t hi = (size_t) g8_hi(F), sc = (size_t) g8_sc(F), d = (size_t) g8_d(F);   // GRID8 only
    static constexpr int tab = F == EF_IQ2XXS ? 768 : F == EF_IQ2XS ? 1024 : F == EF_IQ2S ? 1536 : 2560;
};
template <int F> __device__ __forceinline__ int2 code_tab(const int q4) {
    constexpr uint32_t t0 = FmtK<F>::t0, t1 = FmtK<F>::t1, t2 = FmtK<F>::t2, t3 = FmtK<F>::t3;
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | (((uint32_t) q4 & 0x88888888u) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t0, t1, (uint32_t) q4 >> sh);
        if constexpr (FmtK<F>::signed4) {
            const uint32_t hi = __byte_perm(t2, t3, (uint32_t) q4 >> sh);
            tmp[i] = __byte_perm(lo, hi, sel >> sh);
        } else tmp[i] = lo;
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
__device__ __forceinline__ int2 fp4_tab(const int q4) { return code_tab<EF_MXFP4>(q4); }

// the codebooks of IQ3_XXS [256] and IQ3_S [512]: 4 level numbers (0..7), one per byte; then IQ2_XXS [256], IQ2_XS [512], IQ2_S [1024]
// and IQ1_S [2048]: 8 level numbers (0..3), values 0..3 in the low nibbles, 4..7 in the high ones
constexpr int N_GRID = 4608;
__device__ uint32_t g_grid[N_GRID];
inline void grid_words(uint32_t* t) {   // what k_init_grid takes
    for (int i = 0; i < 768; ++i) { const uint32_t v = i < 256 ? GRID_IQ3XXS[i] : GRID_IQ3S[i - 256]; t[i] = (v & 7) | ((v >> 3) & 7) << 8 | ((v >> 6) & 7) << 16 | ((v >> 9) & 7) << 24; }
    for (int i = 768; i < N_GRID; ++i) {
        const uint32_t v = i < 1024 ? GRID_IQ2XXS[i - 768] : i < 1536 ? GRID_IQ2XS[i - 1024] : i < 2560 ? GRID_IQ2S[i - 1536] : GRID_IQ1S[i - 2560];
        t[i] = 0; for (int j = 0; j < 8; ++j) t[i] |= ((v >> (2 * j)) & 3) << (8 * (j & 3) + 4 * (j >> 2));
    }
}
__global__ void k_init_grid(const uint32_t* src) { for (int i = threadIdx.x; i < N_GRID; i += blockDim.x) g_grid[i] = src[i]; }

// One 32-value block of a half, whatever its format: codes in MXFP4's order (low nibbles = values 0..15, high = 16..31) with
// the scale (and, Q2_K, the minimum) of values 0..15 and 16..31.
template <int F> struct XBlock { uint4 q; float s0, s1, m0, m1; };
template <> struct XBlock<EF_MXFP4> { uint4 q; uint8_t e; };
template <int F> __device__ __forceinline__ void xb_zero(XBlock<F>& o) {
    o.q = make_uint4(0, 0, 0, 0);
    if constexpr (F == EF_MXFP4) o.e = 127; else { o.s0 = o.s1 = o.m0 = o.m1 = 0.f; }
}
__device__ __forceinline__ float h2f(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }
template <int F> __device__ __forceinline__ void xb_load(const uint8_t* h, size_t b, XBlock<F>& o) {   // h: the half, b: the block
    if constexpr (F == EF_MXFP4) {
        o.q = __ldg(reinterpret_cast<const uint4*>(h) + b); o.e = __ldg(h + MX_SC + b);
    } else {
        const size_t s = b >> 3; const int k = (int) (b & 7);
        if constexpr (FmtK<F>::grid8) {
            const uint32_t c = __ldg(reinterpret_cast<const uint32_t*>(h) + b);
            const uint32_t* T = g_grid + FmtK<F>::tab;
            uint32_t up = 0, g = 0;       // the numbers' high bits, a byte each; the signs
            const float d = h2f(h + FmtK<F>::d + s * 2) * FmtK<F>::k;
            if constexpr (F == EF_IQ1S) {
                const uint32_t v = *reinterpret_cast<const uint16_t*>(h + G8_SGN + b * 2);
                up = (v & 7u) | ((v >> 3) & 7u) << 8 | ((v >> 6) & 7u) << 16 | ((v >> 9) & 7u) << 24;
                if (v & 0x8000u) g = 0xffffffffu;
                o.s0 = o.s1 = d * (float) (2u * ((v >> 12) & 7u) + 1u);
            } else {
                g = __ldg(reinterpret_cast<const uint32_t*>(h + G8_SGN) + b);
                if constexpr (F == EF_IQ2S) { const uint32_t v = __ldg(h + FmtK<F>::hi + b); up = (v & 3u) | ((v >> 2) & 3u) << 8 | ((v >> 4) & 3u) << 16 | ((v >> 6) & 3u) << 24; }
                if constexpr (F == EF_IQ2XS) { const uint32_t v = (uint32_t) __ldg(h + FmtK<F>::hi + s * 4 + (k >> 1)) >> (4 * (k & 1)); up = (v & 1u) | ((v >> 1) & 1u) << 8 | ((v >> 2) & 1u) << 16 | ((v >> 3) & 1u) << 24; }
                if constexpr (F == EF_IQ2XXS) { const uint32_t v = (uint32_t) __ldg(h + FmtK<F>::sc + s * 4 + (k >> 1)) >> (4 * (k & 1)); o.s0 = o.s1 = d * (float) (2u * (v & 15u) + 1u); }
                else { const uint32_t v = __ldg(h + FmtK<F>::sc + b); o.s0 = d * (float) (2u * (v & 15u) + 1u); o.s1 = d * (float) (2u * (v >> 4) + 1u); }
            }
            uint32_t t[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) t[l] = __ldg(T + (((c >> (8 * l)) & 255u) | ((up >> (8 * l)) & 255u) << 8));
            constexpr uint32_t M = 0x0f0f0f0fu, S = 0x11111111u;
            o.q = make_uint4(((t[0] & M) | (t[2] & M) << 4) | (g & S) << 2, (((t[0] >> 4) & M) | (t[2] & ~M)) | ((g >> 1) & S) << 2,
                             ((t[1] & M) | (t[3] & M) << 4) | ((g >> 2) & S) << 2, (((t[1] >> 4) & M) | (t[3] & ~M)) | ((g >> 3) & S) << 2);
            o.m0 = o.m1 = 0.f;
            return;
        }
        const uint2 c = __ldg(reinterpret_cast<const uint2*>(h) + b);
        if constexpr (F == EF_IQ3XXS || F == EF_IQ3S) {
            const uint32_t g = __ldg(reinterpret_cast<const uint32_t*>(h + GR_SGN) + b);
            const uint32_t hi = F == EF_IQ3S ? __ldg(h + GR_HI + b) : 0u;
            const uint32_t* T = g_grid + (F == EF_IQ3S ? 256 : 0);
            uint32_t w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // word i: codebook numbers i (values 4i..4i+3) and i + 4 (values 16+4i..)
                uint32_t n0 = (c.x >> (8 * i)) & 255u, n1 = (c.y >> (8 * i)) & 255u;
                if constexpr (F == EF_IQ3S) { n0 |= ((hi >> i) & 1u) << 8; n1 |= ((hi >> (i + 4)) & 1u) << 8; }
                w[i] = __ldg(T + n0) | __ldg(T + n1) << 4 | ((g >> i) & 0x11111111u) << 3;
            }
            o.q = make_uint4(w[0], w[1], w[2], w[3]);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(h + GR_SC) + s);
            o.s0 = o.s1 = h2f(h + GR_D + s * 2) * (float) (2u * ((sc >> (4 * k)) & 15u) + 1u) * FmtK<F>::k; o.m0 = o.m1 = 0.f;
        } else {
            uint32_t w0 = c.x & 0x33333333u, w1 = c.y & 0x33333333u, w2 = (c.x >> 2) & 0x33333333u, w3 = (c.y >> 2) & 0x33333333u;
            if constexpr (F == EF_Q2K) {
                const uint2 sm = __ldg(reinterpret_cast<const uint2*>(h + C2_SC + s * 16) + (k >> 2));
                const uint32_t v = (k & 2 ? sm.y : sm.x) >> (16 * (k & 1));
                const float d = h2f(h + C2_D + s * 4), m = h2f(h + C2_D + s * 4 + 2);
                o.s0 = d * (float) (v & 15u); o.m0 = m * (float) ((v >> 4) & 15u);
                o.s1 = d * (float) ((v >> 8) & 15u); o.m1 = m * (float) ((v >> 12) & 15u);
            } else {
                const uint32_t g = __ldg(reinterpret_cast<const uint32_t*>(h + C3_B2) + b);
                w0 |= (g & 0x11111111u) << 2; w1 |= ((g >> 1) & 0x11111111u) << 2; w2 |= ((g >> 2) & 0x11111111u) << 2; w3 |= ((g >> 3) & 0x11111111u) << 2;
                const uint32_t v = *reinterpret_cast<const uint16_t*>(h + C3_SC + b * 2);
                const float d = h2f(h + C3_D + s * 2) * FmtK<F>::k;
                o.s0 = d * (float) (int8_t) (v & 255u); o.s1 = d * (float) (int8_t) (v >> 8); o.m0 = o.m1 = 0.f;
            }
            o.q = make_uint4(w0, w1, w2, w3);
        }
    }
}
// dot of one 32-value block (16 bytes of nibbles in q, scale e) with x[0..32) held in registers
__device__ __forceinline__ float fp4_block_dot(const uint4 q, const uint8_t e, const float (&x)[32]) {
    const int w[4] = {(int) q.x, (int) q.y, (int) q.z, (int) q.w};
    float lo = 0.f, hi = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int2 v = fp4_tab(w[k]);   // bytes 4k..4k+3: low nibbles = values 4k..4k+3, high = 16+4k..16+4k+3
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            lo += (float) (int8_t) (v.x >> (8 * b)) * x[4 * k + b];
            hi += (float) (int8_t) (v.y >> (8 * b)) * x[16 + 4 * k + b];
        }
    }
    return (lo + hi) * e8m0_gpu(e);
}
// a row of 32-float blocks in shared memory, swizzled so a quarter-warp reading 8 consecutive blocks' float4 #i hits 8
// distinct bank groups: float4 i of block b sits at b*32 + 4*((i + b) & 7)
__device__ __forceinline__ void xs_store(float* xs, int idx, float v) {
    const int b = idx >> 5, k = idx & 31;
    xs[b * 32 + 4 * (((k >> 2) + b) & 7) + (k & 3)] = v;
}
__device__ __forceinline__ void xs_load(const float* xs, int b, float (&x)[32]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(xs + b * 32 + 4 * ((i + b) & 7));
        x[4 * i] = v.x; x[4 * i + 1] = v.y; x[4 * i + 2] = v.z; x[4 * i + 3] = v.w;
    }
}

// dp4a form of one MXFP4 block: 16 bytes of nibbles (q) against 32 int8 activations (xi[0..3] = values 0..15 as 4 x int8x4,
// xi[4..7] = values 16..31); returns the integer dot
__device__ __forceinline__ int fp4_dot_i8(const uint4 q, const int (&xi)[8]) {
    const int w[4] = {(int) q.x, (int) q.y, (int) q.z, (int) q.w};
    int s = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int2 v = fp4_tab(w[k]);
        s = __dp4a(v.x, xi[k], s);
        s = __dp4a(v.y, xi[4 + k], s);
    }
    return s;
}
// block . 32 int8 activations (xi as above), scaled by the block's own scale(s)
template <int F> __device__ __forceinline__ float xb_dot_i8(const XBlock<F>& o, const int (&xi)[8]) {
    if constexpr (F == EF_MXFP4) return (float) fp4_dot_i8(o.q, xi) * e8m0_gpu(o.e);
    else {
        const int w[4] = {(int) o.q.x, (int) o.q.y, (int) o.q.z, (int) o.q.w};
        int lo = 0, hi = 0, xl = 0, xh = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = code_tab<F>(w[k]);
            lo = __dp4a(v.x, xi[k], lo);
            hi = __dp4a(v.y, xi[4 + k], hi);
            if constexpr (F == EF_Q2K) { xl = __dp4a(xi[k], 0x01010101, xl); xh = __dp4a(xi[4 + k], 0x01010101, xh); }
        }
        if constexpr (F == EF_Q2K) return (float) lo * o.s0 + (float) hi * o.s1 - ((float) xl * o.m0 + (float) xh * o.m1);
        else if constexpr (F == EF_IQ3XXS || F == EF_IQ3S) return (float) (lo + hi) * o.s0;
        else return (float) lo * o.s0 + (float) hi * o.s1;
    }
}
// quantize 32 values held one per lane to int8 with a shared scale (amax / 127); returns this lane's int8, writes d
__device__ __forceinline__ int8_t q8_lane(float v, float& d) {
    const float am = warp_max(fabsf(v));
    d = am / 127.f;
    return am > 0.f ? (int8_t) __float2int_rn(v * (127.f / am)) : (int8_t) 0;
}

// the picks (t * 10 + k) whose expert lives on this card, in order, into pl[0..n): every block builds the list itself
__device__ __forceinline__ int present_picks(const int* __restrict__ slot, const int* __restrict__ ids, int T, int* pl, int* on) {
    for (int i = threadIdx.x; i < T * N_USED; i += blockDim.x) on[i] = slot[ids[i]];
    __syncthreads();
    __shared__ int n_s;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < T * N_USED; ++i) if (on[i] >= 0) pl[n++] = i;
        n_s = n;
    }
    __syncthreads();
    return n_s;
}

// group present picks by expert VRAM slot so each unique expert matrix is streamed from VRAM once per block
__device__ __forceinline__ int present_picks_grouped(const int* __restrict__ slot, const int* __restrict__ ids, int T,
                                                     int* uslot, int* uoff, int* upick, int* on) {
    const int total = T * N_USED;
    for (int i = threadIdx.x; i < total; i += blockDim.x) on[i] = slot[ids[i]];
    __syncthreads();
    __shared__ int nu_s;
    if (threadIdx.x == 0) {
        int ucnt[MAXT * N_USED];
        int uid[MAXT * N_USED];
        int nu = 0;
        for (int i = 0; i < total; ++i) {
            const int sl = on[i];
            if (sl < 0) { uid[i] = -1; continue; }
            int f = -1;
            for (int u = 0; u < nu; ++u) if (uslot[u] == sl) { f = u; break; }
            if (f < 0) { f = nu++; uslot[f] = sl; ucnt[f] = 0; }
            uid[i] = f;
            ++ucnt[f];
        }
        int cur[MAXT * N_USED];
        int acc = 0;
        for (int u = 0; u < nu; ++u) { uoff[u] = acc; cur[u] = acc; acc += ucnt[u]; }
        uoff[nu] = acc;
        for (int i = 0; i < total; ++i) if (uid[i] >= 0) upick[cur[uid[i]]++] = i;
        nu_s = nu;
    }
    __syncthreads();
    return nu_s;
}

// an expert half's block b with LDCS: MXFP4 codes and scales are streamed (__ldcs, they are read once per step and would
// only push other data out of L2); the other formats load as xb_load does
template <int F, bool LDCS> __device__ __forceinline__ void xb_load_s(const uint8_t* h, size_t b, XBlock<F>& o) {
    if constexpr (F == EF_MXFP4 && LDCS) { o.q = __ldcs(reinterpret_cast<const uint4*>(h) + b); o.e = __ldcs(h + MX_SC + b); }
    else xb_load<F>(h, b, o);
}

// this card's share of the experts it fetches (fetch_pick): copied from RAM (mapped) into its staging slots, which fslot then names.  A few
// blocks keep the PCIe link full; the card's other kernels run beside them.  Every thread moves 16 bytes of a 4 KB piece at a time.
__global__ void __launch_bounds__(256) k_fetch(const int* __restrict__ ids, int T, const int* __restrict__ host, const uint8_t* __restrict__ hpool, size_t bytes,
                                               FetchCost f, int self, uint8_t* __restrict__ stage, size_t slot_units, int* __restrict__ fslot) {
    __shared__ int id[MAXT * N_USED], on[MAXT * N_USED], u[MAXT * N_USED], cnt[MAXT * N_USED], pick[FETCH_MAX * MAX_CARDS], at[FETCH_MAX], k_s;
    const int n = T * N_USED, tid = threadIdx.x;
    if (tid < n) { id[tid] = ids[tid]; on[tid] = host[id[tid]]; }
    if (blockIdx.x == 0) for (int i = tid; i < N_EXPERT; i += 256) fslot[i] = -1;
    __syncthreads();
    if (tid == 0) {
        const int k = fetch_pick(id, on, n, f, pick, u, cnt);
        int m = 0;
        for (int i = self; i < k; i += f.cards) {
            int j = 0; while (id[j] != pick[i]) ++j;
            at[m] = on[j]; if (blockIdx.x == 0) fslot[pick[i]] = (int) (m * slot_units); ++m;
        }
        k_s = m;
    }
    __syncthreads();
    const int m = k_s; const size_t np = bytes / 4096;
    for (size_t p = blockIdx.x; p < np * m; p += gridDim.x) {
        const size_t e = p / np, o = (p % np) * 4096;
        reinterpret_cast<uint4*>(stage + e * slot_units * UNIT + o)[tid] = __ldcs(reinterpret_cast<const uint4*>(hpool + (size_t) at[e] * UNIT + o) + tid);
    }
}

// up: hq/hd[pick] = q8(relu2c(UP_e . latent[t])) for the picks on this card.  grid FF_EXP / 32 (32 rows per block), 256
// threads: 8 warps x 4 rows, lanes 0..23 one block each.  The block walks the present picks in order; with DEDUP it walks
// them grouped by expert and loads each expert's rows once for all its picks.
template <int F, bool LDCS = false, bool DEDUP = false>
__global__ void __launch_bounds__(256) k_exp_up(const uint8_t* __restrict__ pool, const int* __restrict__ slot, const int* __restrict__ ids,
                                                int T, const float* __restrict__ latent, int8_t* __restrict__ hq, float* __restrict__ hd) {
    constexpr int NB = LATENT / 32;
    __shared__ __align__(16) int8_t xq[LATENT];
    __shared__ float xd[NB];
    __shared__ float hv[32];
    __shared__ int pl[MAXT * N_USED], on[MAXT * N_USED];
    __shared__ int uslot[DEDUP ? MAXT * N_USED : 1], uoff[DEDUP ? MAXT * N_USED + 1 : 1];
    int ng;   // groups: experts (DEDUP) or picks
    if constexpr (DEDUP) ng = present_picks_grouped(slot, ids, T, uslot, uoff, pl, on);
    else ng = present_picks(slot, ids, T, pl, on);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const bool act = lane < NB;
    const int r0 = blockIdx.x * 32 + w * 4;
    int last_t = -1;
    for (int u = 0; u < ng; ++u) {
        const int m0 = DEDUP ? uoff[u] : u, m1 = DEDUP ? uoff[u + 1] : u + 1;
        const uint8_t* base = pool + (size_t) (DEDUP ? uslot[u] : on[pl[u]]) * UNIT;
        XBlock<F> bv[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            if (act) xb_load_s<F, LDCS>(base, (size_t) (r0 + rr) * NB + lane, bv[rr]);
            else xb_zero<F>(bv[rr]);
        }
        for (int m = m0; m < m1; ++m) {
            const int p = pl[m], t = p / N_USED;
            __syncthreads();   // the previous pick's readers of xq / hv are done
            if (t != last_t) {
                for (int b = w; b < NB; b += 8) {
                    float d;
                    xq[b * 32 + lane] = q8_lane(latent[(size_t) t * LATENT + b * 32 + lane], d);
                    if (lane == 0) xd[b] = d;
                }
                last_t = t;
                __syncthreads();
            }
            int xi[8];
            {
                const int4* xp = reinterpret_cast<const int4*>(xq + (act ? lane : 0) * 32);
                const int4 a = xp[0], b = xp[1];
                xi[0] = a.x; xi[1] = a.y; xi[2] = a.z; xi[3] = a.w; xi[4] = b.x; xi[5] = b.y; xi[6] = b.z; xi[7] = b.w;
            }
            const float dx = act ? xd[lane] : 0.f;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float acc = warp_sum(xb_dot_i8<F>(bv[rr], xi) * dx);
                if (lane == 0) hv[w * 4 + rr] = relu2c(acc);
            }
            __syncthreads();
            if (w == 0) {   // the block's 32 h values = one int8 block
                float d;
                hq[(size_t) p * FF_EXP + blockIdx.x * 32 + lane] = q8_lane(hv[lane], d);
                if (lane == 0) hd[(size_t) p * (FF_EXP / 32) + blockIdx.x] = d;
            }
        }
    }
}

// down + the weighted sum over this card's picks: part[t][r] = sum_k w * DOWN_e[r] . h[t*10+k] (zero for a row with no pick
// here), in pick order, or with DEDUP grouped by expert (each expert's rows loaded once).  grid LATENT / 8, 128 threads:
// 4 warps x 2 rows, 4 blocks per lane (4096 = 128 blocks).
template <int F, bool LDCS = false, bool DEDUP = false>
__global__ void __launch_bounds__(128) k_exp_down(const uint8_t* __restrict__ pool, size_t dn_off, const int* __restrict__ slot, const int* __restrict__ ids,
                                                  const float* __restrict__ wts, int T, const int8_t* __restrict__ hq,
                                                  const float* __restrict__ hd, float* __restrict__ part, int ldo, int add) {
    constexpr int NB = FF_EXP / 32;
    __shared__ int pl[MAXT * N_USED], on[MAXT * N_USED];
    __shared__ int uslot[DEDUP ? MAXT * N_USED : 1], uoff[DEDUP ? MAXT * N_USED + 1 : 1];
    int ng;
    if constexpr (DEDUP) ng = present_picks_grouped(slot, ids, T, uslot, uoff, pl, on);
    else ng = present_picks(slot, ids, T, pl, on);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int r0 = blockIdx.x * 8 + w * 2;
    float out[MAXT][2];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) { out[t][0] = 0.f; out[t][1] = 0.f; }
    for (int u = 0; u < ng; ++u) {
        const int m0 = DEDUP ? uoff[u] : u, m1 = DEDUP ? uoff[u + 1] : u + 1;
        const uint8_t* base = pool + (size_t) (DEDUP ? uslot[u] : on[pl[u]]) * UNIT + dn_off;
        XBlock<F> bv[2][4];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
            for (int j = 0; j < 4; ++j) xb_load_s<F, LDCS>(base, (size_t) (r0 + rr) * NB + lane + 32 * j, bv[rr][j]);
        for (int m = m0; m < m1; ++m) {
            const int p = pl[m], t = p / N_USED;
            float acc[2] = {0.f, 0.f};
            const int4* h4 = reinterpret_cast<const int4*>(hq + (size_t) p * FF_EXP);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = lane + 32 * j;
                const int4 a = __ldg(h4 + 2 * b), c = __ldg(h4 + 2 * b + 1);
                const int xi[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
                const float dh = __ldg(hd + (size_t) p * NB + b);
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) acc[rr] += xb_dot_i8<F>(bv[rr][j], xi) * dh;
            }
            const float wk = wts[p];
            const float v0 = warp_sum(acc[0]) * wk, v1 = warp_sum(acc[1]) * wk;
#pragma unroll
            for (int tt = 0; tt < MAXT; ++tt) if (tt == t) { out[tt][0] += v0; out[tt][1] += v1; }
        }
    }
    if (lane == 0 && !(add && ng == 0))
        for (int t = 0; t < T; ++t) { float* p = part + (size_t) t * ldo + r0; p[0] = add ? p[0] + out[t][0] : out[t][0]; p[1] = add ? p[1] + out[t][1] : out[t][1]; }
}

// MX4C-256 sparse column-tiled decode for MXFP4 routed experts (all GPUs + MTP 512 experts).
// k_exp_up_mx4c writes pre-weighted FP32 relu2c activations and zero-atomic nz_mask, plus zeros part.
// k_exp_down_mx4c launches a fixed persistent grid (3 x 28) saturating all SMs with zero host syncs.
struct ExpMx4cWork {
    int nu;
    int uslot[MAXT * N_USED];
    int uoff[MAXT * N_USED + 1];
    int ut[MAXT * N_USED];
    uint32_t nz_mask[MAXT * N_USED][FF_EXP / 32];
    float h_f[MAXT * N_USED * FF_EXP];
};

// Keep the first occurrence of each expert and the order of its token rows.
// With up to three rows the picks fit in one warp. The low half of the scan
// counts unique slots and the high half counts the picks belonging to them.
__device__ __forceinline__ int mx4c_groups(const int* slot, const int* ids, int T,
                                            int* slots, int* off, int* picks, int* scratch) {
    const int total = T * N_USED, tid = threadIdx.x;
    if (total > 32) return present_picks_grouped(slot, ids, T, slots, off, picks, scratch);
    if (tid < 32) {
        const int sl = tid < total ? slot[ids[tid]] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, sl);
        const int first = __ffs(peers) - 1;
        const bool leader = sl >= 0 && tid == first;
        const int count = leader ? 1 + (__popc(peers) << 16) : 0;
        int scan = count;
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, scan, d);
            if (tid >= d) scan += v;
        }
        const int base = __shfl_sync(0xffffffffu, scan - count, first);
        if (leader) {
            slots[base & 65535] = sl;
            off[base & 65535] = base >> 16;
        }
        if (sl >= 0) picks[(base >> 16) + __popc(peers & ((1u << tid) - 1))] = tid;
        if (tid == 31) {
            scratch[0] = scan & 65535;
            off[scan & 65535] = scan >> 16;
        }
    }
    __syncthreads();
    return scratch[0];
}

template <bool LDCS = true>
__global__ void __launch_bounds__(256) k_exp_up_mx4c(const uint8_t* __restrict__ pool, const int* __restrict__ slot,
                                                     const int* __restrict__ ids, const float* __restrict__ wts,
                                                     int T, const float* __restrict__ latent,
                                                     ExpMx4cWork* __restrict__ work, float* __restrict__ part, int ldo, int add) {
    constexpr int NB = LATENT / 32;
    __shared__ __align__(16) int8_t xq[LATENT];
    __shared__ float xd[NB];
    __shared__ float hv[32];
    __shared__ int pl[MAXT * N_USED], on[MAXT * N_USED];
    __shared__ int uslot[MAXT * N_USED], uoff[MAXT * N_USED + 1];
    const int ng = mx4c_groups(slot, ids, T, uslot, uoff, pl, on);
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) work->nu = ng;
        if (threadIdx.x < ng) work->uslot[threadIdx.x] = uslot[threadIdx.x];
        if (threadIdx.x <= ng) work->uoff[threadIdx.x] = uoff[threadIdx.x];
        const int ntot = ng > 0 ? uoff[ng] : 0;
        if (threadIdx.x < ntot) work->ut[threadIdx.x] = pl[threadIdx.x] / N_USED;
        if (!add) for (int i = threadIdx.x; i < T * LATENT; i += blockDim.x) {
            const int t = i / LATENT, c = i - t * LATENT;
            part[(size_t) t * ldo + c] = 0.f;
        }
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const bool act = lane < NB;
    const int r0 = blockIdx.x * 32 + w * 4;
    int last_t = -1;
    for (int u = 0; u < ng; ++u) {
        const int m0 = uoff[u], m1 = uoff[u + 1];
        const uint8_t* base = pool + (size_t) uslot[u] * UNIT;
        XBlock<EF_MXFP4> bv[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            if (act) xb_load_s<EF_MXFP4, LDCS>(base, (size_t) (r0 + rr) * NB + lane, bv[rr]);
            else xb_zero<EF_MXFP4>(bv[rr]);
        }
        uint32_t nz_m = 0u;
        for (int m = m0; m < m1; ++m) {
            const int p = pl[m], t = p / N_USED;
            const float wk = wts[p];
            __syncthreads();
            if (t != last_t) {
                for (int b = w; b < NB; b += 8) {
                    float d;
                    xq[b * 32 + lane] = q8_lane(latent[(size_t) t * LATENT + b * 32 + lane], d);
                    if (lane == 0) xd[b] = d;
                }
                last_t = t;
                __syncthreads();
            }
            int xi[8];
            {
                const int4* xp = reinterpret_cast<const int4*>(xq + (act ? lane : 0) * 32);
                const int4 a = xp[0], b = xp[1];
                xi[0] = a.x; xi[1] = a.y; xi[2] = a.z; xi[3] = a.w; xi[4] = b.x; xi[5] = b.y; xi[6] = b.z; xi[7] = b.w;
            }
            const float dx = act ? xd[lane] : 0.f;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float acc = warp_sum(xb_dot_i8<EF_MXFP4>(bv[rr], xi) * dx);
                if (lane == 0) hv[w * 4 + rr] = wk * relu2c(acc);
            }
            __syncthreads();
            if (w == 0) {
                const float val = hv[lane];
                work->h_f[(size_t) m * FF_EXP + blockIdx.x * 32 + lane] = val;
                nz_m |= __ballot_sync(0xffffffffu, val != 0.f);
            }
        }
        if (w == 0 && lane == 0) work->nz_mask[u][blockIdx.x] = nz_m;
    }
}

__global__ void __launch_bounds__(256) k_exp_down_mx4c(const uint8_t* __restrict__ pool, size_t dn_off,
                                                       const ExpMx4cWork* __restrict__ work,
                                                       float* __restrict__ part, int ldo) {
    const int nu = work->nu;
    if (nu <= 0) return;
    constexpr int NW = 8, NB = FF_EXP / 32;
    const int rt = blockIdx.x, pid = blockIdx.y, P = gridDim.y;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int KS = (nu <= 3) ? 8 : ((nu <= 7) ? 4 : ((nu <= 14) ? 2 : 1));
    const int total_jobs = nu * KS;
    __shared__ float sm[NW][8][32];

    auto acc8 = [&](uint32_t q8, float hv, float* ba) {
        const int2 v = fp4_tab((int) q8);
        ba[0] = fmaf(hv, (float) (int8_t) (v.x),       ba[0]);
        ba[1] = fmaf(hv, (float) (int8_t) (v.y),       ba[1]);
        ba[2] = fmaf(hv, (float) (int8_t) (v.x >> 8),  ba[2]);
        ba[3] = fmaf(hv, (float) (int8_t) (v.y >> 8),  ba[3]);
        ba[4] = fmaf(hv, (float) (int8_t) (v.x >> 16), ba[4]);
        ba[5] = fmaf(hv, (float) (int8_t) (v.y >> 16), ba[5]);
        ba[6] = fmaf(hv, (float) (int8_t) (v.x >> 24), ba[6]);
        ba[7] = fmaf(hv, (float) (int8_t) (v.y >> 24), ba[7]);
    };
    auto reduce_store = [&](const float* a, int tok) {
#pragma unroll
        for (int r = 0; r < 8; ++r) sm[wave][r][lane] = a[r];
        __syncthreads();
        const int rr = tid >> 5, ll = tid & 31;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) s += sm[w][rr][ll];
        if (s != 0.f) atomicAdd(&part[(size_t) tok * ldo + rt * 256 + ll * 8 + rr], s);
        __syncthreads();
    };

    for (int job = pid; job < total_jobs; job += P) {
        const int u = job / KS, ks_id = job % KS;
        const int sl = work->uslot[u];
        const int m0 = work->uoff[u], m1 = work->uoff[u + 1], m = m1 - m0;
        const uint8_t* dn = pool + (size_t) sl * UNIT + dn_off;
        const int total_w = KS * NW, wid = ks_id * NW + wave;
        const int b0 = (NB * wid) / total_w, b1 = (NB * (wid + 1)) / total_w;
        if (m == 1) {
            float a[8] = {};
            const float* hp = work->h_f + (size_t) m0 * FF_EXP;
            for (int b = b0; b < b1; ++b) {
                uint32_t mask = work->nz_mask[u][b];
                if (!mask) continue;
                const size_t tile = (size_t) b * 3 + rt;
                const uint2 sc8 = __ldg(reinterpret_cast<const uint2*>(dn + MX_SC + tile * 256) + lane);
                const uint8_t* tbase = dn + tile * (32 * 128);
                float ba[8] = {};
                while (mask) {
                    const int j0 = __ffs(mask) - 1; mask &= mask - 1;
                    if (mask) {
                        const int j1 = __ffs(mask) - 1; mask &= mask - 1;
                        const uint32_t q0 = __ldcs(reinterpret_cast<const uint32_t*>(tbase + (size_t) j0 * 128) + lane);
                        const uint32_t q1 = __ldcs(reinterpret_cast<const uint32_t*>(tbase + (size_t) j1 * 128) + lane);
                        acc8(q0, hp[b * 32 + j0], ba);
                        acc8(q1, hp[b * 32 + j1], ba);
                    } else {
                        const uint32_t q0 = __ldcs(reinterpret_cast<const uint32_t*>(tbase + (size_t) j0 * 128) + lane);
                        acc8(q0, hp[b * 32 + j0], ba);
                    }
                }
                a[0] = fmaf(ba[0], e8m0_gpu(sc8.x & 0xFFu),         a[0]);
                a[1] = fmaf(ba[1], e8m0_gpu((sc8.x >> 8) & 0xFFu),  a[1]);
                a[2] = fmaf(ba[2], e8m0_gpu((sc8.x >> 16) & 0xFFu), a[2]);
                a[3] = fmaf(ba[3], e8m0_gpu(sc8.x >> 24),           a[3]);
                a[4] = fmaf(ba[4], e8m0_gpu(sc8.y & 0xFFu),         a[4]);
                a[5] = fmaf(ba[5], e8m0_gpu((sc8.y >> 8) & 0xFFu),  a[5]);
                a[6] = fmaf(ba[6], e8m0_gpu((sc8.y >> 16) & 0xFFu), a[6]);
                a[7] = fmaf(ba[7], e8m0_gpu(sc8.y >> 24),           a[7]);
            }
            reduce_store(a, work->ut[m0]);
        } else {
            for (int c0 = 0; c0 < m; c0 += 2) {
                const bool two = (c0 + 1 < m);
                float a[8] = {}, b_[8] = {};
                const float* hp0 = work->h_f + (size_t) (m0 + c0) * FF_EXP;
                const float* hp1 = work->h_f + (size_t) (m0 + c0 + 1) * FF_EXP;
                for (int b = b0; b < b1; ++b) {
                    uint32_t mask = work->nz_mask[u][b];
                    if (!mask) continue;
                    const size_t tile = (size_t) b * 3 + rt;
                    const uint2 sc8 = __ldg(reinterpret_cast<const uint2*>(dn + MX_SC + tile * 256) + lane);
                    const uint8_t* tbase = dn + tile * (32 * 128);
                    float ba[8] = {}, bb[8] = {};
                    while (mask) {
                        const int j = __ffs(mask) - 1; mask &= mask - 1;
                        const uint32_t q8 = __ldcs(reinterpret_cast<const uint32_t*>(tbase + (size_t) j * 128) + lane);
                        const int2 v = fp4_tab((int) q8);
                        const float w0 = (float)(int8_t)(v.x),       w1 = (float)(int8_t)(v.y);
                        const float w2 = (float)(int8_t)(v.x >> 8),  w3 = (float)(int8_t)(v.y >> 8);
                        const float w4 = (float)(int8_t)(v.x >> 16), w5 = (float)(int8_t)(v.y >> 16);
                        const float w6 = (float)(int8_t)(v.x >> 24), w7 = (float)(int8_t)(v.y >> 24);
                        const float h0 = hp0[b * 32 + j];
                        ba[0]=fmaf(h0,w0,ba[0]); ba[1]=fmaf(h0,w1,ba[1]); ba[2]=fmaf(h0,w2,ba[2]); ba[3]=fmaf(h0,w3,ba[3]);
                        ba[4]=fmaf(h0,w4,ba[4]); ba[5]=fmaf(h0,w5,ba[5]); ba[6]=fmaf(h0,w6,ba[6]); ba[7]=fmaf(h0,w7,ba[7]);
                        if (two) {
                            const float h1 = hp1[b * 32 + j];
                            bb[0]=fmaf(h1,w0,bb[0]); bb[1]=fmaf(h1,w1,bb[1]); bb[2]=fmaf(h1,w2,bb[2]); bb[3]=fmaf(h1,w3,bb[3]);
                            bb[4]=fmaf(h1,w4,bb[4]); bb[5]=fmaf(h1,w5,bb[5]); bb[6]=fmaf(h1,w6,bb[6]); bb[7]=fmaf(h1,w7,bb[7]);
                        }
                    }
                    const float s0=e8m0_gpu(sc8.x&0xFFu), s1=e8m0_gpu((sc8.x>>8)&0xFFu), s2=e8m0_gpu((sc8.x>>16)&0xFFu), s3=e8m0_gpu(sc8.x>>24);
                    const float s4=e8m0_gpu(sc8.y&0xFFu), s5=e8m0_gpu((sc8.y>>8)&0xFFu), s6=e8m0_gpu((sc8.y>>16)&0xFFu), s7=e8m0_gpu(sc8.y>>24);
                    a[0]=fmaf(ba[0],s0,a[0]); a[1]=fmaf(ba[1],s1,a[1]); a[2]=fmaf(ba[2],s2,a[2]); a[3]=fmaf(ba[3],s3,a[3]);
                    a[4]=fmaf(ba[4],s4,a[4]); a[5]=fmaf(ba[5],s5,a[5]); a[6]=fmaf(ba[6],s6,a[6]); a[7]=fmaf(ba[7],s7,a[7]);
                    if (two) {
                        b_[0]=fmaf(bb[0],s0,b_[0]); b_[1]=fmaf(bb[1],s1,b_[1]); b_[2]=fmaf(bb[2],s2,b_[2]); b_[3]=fmaf(bb[3],s3,b_[3]);
                        b_[4]=fmaf(bb[4],s4,b_[4]); b_[5]=fmaf(bb[5],s5,b_[5]); b_[6]=fmaf(bb[6],s6,b_[6]); b_[7]=fmaf(bb[7],s7,b_[7]);
                    }
                }
                reduce_store(a, work->ut[m0 + c0]);
                if (two) reduce_store(b_, work->ut[m0 + c0 + 1]);
            }
        }
    }
}

// Fast MXFP4 row-major GEMV against Q8_0 activations (for NC_DRAFT_MXFP4 65K draft head on sm_86).
// K = N_EMBD = 3072 -> NB = 96 blocks of 32 = 3 blocks per lane with WPR = 1 (or 1 block/lane with WPR = 3).
template <int T, int WP = 4, int WPR = 1>
__global__ void __launch_bounds__(WP * 32) k_gemv_mx4_i8(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                         int K, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                         float* __restrict__ y, int ldy, int N) {
    constexpr int RPB = WP / WPR;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, lr = warp / WPR, lw = warp % WPR;
    const int n = blockIdx.x * RPB + lr;
    if (n >= N) return;
    const int nb = K >> 5;
    const uint4* wq = reinterpret_cast<const uint4*>(W) + (size_t) n * nb;
    const uint8_t* ws = S + (size_t) n * nb;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int b = lane + lw * 32; b < nb; b += 32 * WPR) {
        const uint4 q = __ldcs(wq + b);
        const float sw = e8m0_gpu(__ldcs(ws + b));
        const int2 v0 = fp4_tab((int) q.x), v1 = fp4_tab((int) q.y);
        const int2 v2 = fp4_tab((int) q.z), v3 = fp4_tab((int) q.w);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4* xp = reinterpret_cast<const int4*>(xq + (size_t) t * K + (size_t) b * 32);
            const int4 a = __ldg(xp), c = __ldg(xp + 1);
            int d = 0;
            d = __dp4a(v0.x, a.x, d); d = __dp4a(v0.y, c.x, d);
            d = __dp4a(v1.x, a.y, d); d = __dp4a(v1.y, c.y, d);
            d = __dp4a(v2.x, a.z, d); d = __dp4a(v2.y, c.z, d);
            d = __dp4a(v3.x, a.w, d); d = __dp4a(v3.y, c.w, d);
            acc[t] += (float) d * (sw * __ldg(xd + (size_t) t * nb + b));
        }
    }
    if constexpr (WPR == 1) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) t * ldy + n] = s;
        }
    } else {
        __shared__ float sm[RPB][WPR][T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) sm[lr][lw][t] = s;
        }
        __syncthreads();
        if (lw == 0 && lane < T) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < WPR; ++w) s += sm[lr][w][lane];
            y[(size_t) lane * ldy + n] = s;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------ GDP
// One block per local head (HL blocks), 256 threads; rows t = 0..T-1 in order (the recurrence).  proj[t] holds this
// card's [q(HL*128) | k(3 x HL*128) | v(3 x HL*64) | gate(HL*64) | beta(3 x HL) | alpha(HL)].  conv_state [3][CHL] (oldest
// first), state [HL][128][64] (k-major) per layer.  out[t][hl*64 + j].
struct GdpArgs {
    const float* proj; int ldp;
    const float* conv_w;       // [CHL][4]
    float* conv_hist;          // [MAXT][3][CHL]: the conv state after each row (row row_in = the state before this call)
    float* state_hist;         // [MAXT][HL][128][64]: the recurrent state after each row (row row_in = the state before)
    int row_in;
    const int* seg;            // parallel decode: per row, the slot whose state row t starts from (-1: the row before)
    const float* sstate;       // [slots][HL][128][64] committed states
    const float* sconv;        // [slots][3][CHL] committed conv states
    const float* a;            // [HL] (ssm_a)
    const float* dt_b;         // [HL]
    const float* norm;         // [HL*64]
    float* out; int ldo;
    int HL, T;
    int8_t* xq = nullptr;
    float* xd = nullptr;
};

// The state is read from row row_in of the histories and the state after row t is written to row t, so a rollback to
// "keep k rows" is just row_in = k - 1 for the next call (each block reads its head's state before it writes any row).
__global__ void k_gdp(GdpArgs g) {
    const int hl = blockIdx.x, tid = threadIdx.x;
    const int HL = g.HL, CHL = HL * (GDP_D + GDP_R * (GDP_D + GDP_V));
    constexpr int NCH = GDP_D + GDP_R * (GDP_D + GDP_V);   // 704 channels per head
    constexpr int CPT = (NCH + 255) / 256;                 // channels per thread (blockDim 256)
    __shared__ float q[GDP_D], k[GDP_R][GDP_D], v[GDP_R][GDP_V];
    __shared__ float red[32], part[4][GDP_V], kv[GDP_V];
    // this head's channels in the card's channel order
    auto chan = [&](int which, int s, int i) -> int {   // which 0 = q, 1 = k, 2 = v
        if (which == 0) return hl * GDP_D + i;
        if (which == 1) return HL * GDP_D + s * HL * GDP_D + hl * GDP_D + i;
        return HL * GDP_D * (1 + GDP_R) + s * HL * GDP_V + hl * GDP_V + i;
    };
    const int j = tid & 63, ic = tid >> 6;   // v column, k chunk of 32
    float S[32];
    const size_t SH = (size_t) HL * GDP_D * GDP_V;
    const float* st = g.state_hist + (size_t) g.row_in * SH + (size_t) hl * GDP_D * GDP_V;
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = st[(ic * 32 + i) * GDP_V + j];
    // this thread's conv channels and their 3-deep histories
    int cc[CPT], cwhich[CPT], cs_[CPT], ci[CPT];
    float c0[CPT], c1[CPT], c2[CPT], w0[CPT], w1[CPT], w2[CPT], w3[CPT];
    const float* ch_in = g.conv_hist + (size_t) g.row_in * 3 * CHL;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
        const int idx = tid + 256 * u;
        cc[u] = -1;
        if (idx >= NCH) continue;
        int which, s, i;
        if (idx < GDP_D) { which = 0; s = 0; i = idx; }
        else if (idx < GDP_D * (1 + GDP_R)) { which = 1; s = (idx - GDP_D) / GDP_D; i = (idx - GDP_D) % GDP_D; }
        else { which = 2; s = (idx - GDP_D * (1 + GDP_R)) / GDP_V; i = (idx - GDP_D * (1 + GDP_R)) % GDP_V; }
        const int c = chan(which, s, i);
        cc[u] = c; cwhich[u] = which; cs_[u] = s; ci[u] = i;
        c0[u] = ch_in[c]; c1[u] = ch_in[CHL + c]; c2[u] = ch_in[2 * CHL + c];
        const float* w = g.conv_w + (size_t) c * 4;
        w0[u] = w[0]; w1[u] = w[1]; w2[u] = w[2]; w3[u] = w[3];
    }
    const float A = g.a[hl], dtb = g.dt_b[hl];
    const float scale = rsqrtf((float) GDP_D);
    for (int t = 0; t < g.T; ++t) {
        if (g.seg && g.seg[t] >= 0) {   // another sequence's rows start: its committed state and conv history
            const float* sst = g.sstate + (size_t) g.seg[t] * SH + (size_t) hl * GDP_D * GDP_V;
#pragma unroll
            for (int i = 0; i < 32; ++i) S[i] = sst[(ic * 32 + i) * GDP_V + j];
            const float* sch = g.sconv + (size_t) g.seg[t] * 3 * CHL;
#pragma unroll
            for (int u = 0; u < CPT; ++u) {
                if (cc[u] < 0) continue;
                c0[u] = sch[cc[u]]; c1[u] = sch[CHL + cc[u]]; c2[u] = sch[2 * CHL + cc[u]];
            }
        }
        const float* p = g.proj + (size_t) t * g.ldp;
        float* ch_out = g.conv_hist + (size_t) t * 3 * CHL;
        // conv + silu for this head's 704 channels
#pragma unroll
        for (int u = 0; u < CPT; ++u) {
            if (cc[u] < 0) continue;
            const int c = cc[u];
            const float x3 = p[c];
            const float y = c0[u] * w0[u] + c1[u] * w1[u] + c2[u] * w2[u] + x3 * w3[u];
            c0[u] = c1[u]; c1[u] = c2[u]; c2[u] = x3;
            ch_out[c] = c0[u]; ch_out[CHL + c] = c1[u]; ch_out[2 * CHL + c] = c2[u];
            const float sy = siluf_(y);
            if (cwhich[u] == 0) q[ci[u]] = sy; else if (cwhich[u] == 1) k[cs_[u]][ci[u]] = sy; else v[cs_[u]][ci[u]] = sy;
        }
        __syncthreads();
        // l2 norms (eps 1e-6 on the sum of squares): q and the 3 k
        for (int which = 0; which < 1 + GDP_R; ++which) {
            float* vec = which == 0 ? q : k[which - 1];
            const float x = tid < GDP_D ? vec[tid] : 0.f;
            const float ss = block_sum(x * x, red);
            __syncthreads();
            if (tid < GDP_D) vec[tid] = x * rsqrtf(ss + 1e-6f);
            __syncthreads();
        }
        const float* tail = p + HL * GDP_D * (1 + GDP_R) + HL * GDP_V * GDP_R + HL * GDP_V;   // beta, then alpha
        const float gdec = expf(softplusf_(tail[GDP_R * HL + hl] + dtb) * A);
        float o = 0.f;
        for (int s = 0; s < GDP_R; ++s) {
            const float beta = sigmoidf_(tail[s * HL + hl]);
            if (s == 0) {
#pragma unroll
                for (int i = 0; i < 32; ++i) S[i] *= gdec;
            }
            float ks = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) ks += S[i] * k[s][ic * 32 + i];
            part[ic][j] = ks;
            __syncthreads();
            if (tid < GDP_V) kv[tid] = (v[s][tid] - (part[0][tid] + part[1][tid] + part[2][tid] + part[3][tid])) * beta;
            __syncthreads();
            const float d = kv[j];
#pragma unroll
            for (int i = 0; i < 32; ++i) S[i] += k[s][ic * 32 + i] * d;
            if (s == GDP_R - 1) {
                float qs = 0.f;
#pragma unroll
                for (int i = 0; i < 32; ++i) qs += S[i] * q[ic * 32 + i];
                __syncthreads();
                part[ic][j] = qs;
                __syncthreads();
                if (tid < GDP_V) o = (part[0][tid] + part[1][tid] + part[2][tid] + part[3][tid]) * scale;
            }
            __syncthreads();
        }
        // gate, per-head RMS norm (64), ssm_norm
        const float* gate = p + HL * GDP_D * (1 + GDP_R) + HL * GDP_V * GDP_R;
        if (tid < GDP_V) o *= siluf_(gate[hl * GDP_V + tid]);
        const float ss = block_sum(tid < GDP_V ? o * o : 0.f, red);
        if (tid < GDP_V) {
            const float outv = o * rsqrtf(ss / GDP_V + RMS_EPS) * g.norm[hl * GDP_V + tid];
            g.out[(size_t) t * g.ldo + hl * GDP_V + tid] = outv;
            if (g.xq) {
                float d;
                g.xq[(size_t) t * g.ldo + hl * GDP_V + tid] = q8_lane(outv, d);
                if ((tid & 31) == 0) g.xd[(size_t) t * (g.ldo >> 5) + hl * 2 + (tid >> 5)] = d;
            }
        }
        // the state after row t
        float* stw = g.state_hist + (size_t) t * SH + (size_t) hl * GDP_D * GDP_V;
#pragma unroll
        for (int i = 0; i < 32; ++i) stw[(ic * 32 + i) * GDP_V + j] = S[i];
        __syncthreads();
    }
}

// parallel decode: the state after the kept row of each sequence becomes its committed state.  grid (GDP layers, commits)
struct GdpSlotPtr { const float* sh; const float* ch; float* ss; float* sc; };
struct CommitRows { int row[MAXT], slot[MAXT]; };
__global__ void k_gdp_commit(const GdpSlotPtr* __restrict__ L, int SH, int C3, CommitRows cr) {
    const GdpSlotPtr p = L[blockIdx.x];
    const int r = cr.row[blockIdx.y], s = cr.slot[blockIdx.y];
    const float4* a = reinterpret_cast<const float4*>(p.sh + (size_t) r * SH);
    float4* b = reinterpret_cast<float4*>(p.ss + (size_t) s * SH);
    for (int i = threadIdx.x; i < SH / 4; i += blockDim.x) b[i] = a[i];
    for (int i = threadIdx.x; i < C3; i += blockDim.x) p.sc[(size_t) s * C3 + i] = p.ch[(size_t) r * C3 + i];
}

// ------------------------------------------------------------------------------------------------------------- MQA
// K/V caches: [ctx][256] half; indexer key cache [ctx][128] half.
// Append rows t of the projections to the caches at pos0 + t.  proj[t] = [q qw | k 256 | v 256 | ik 128 | iw 4] (qw = this
// card's q heads x 256); ik is LayerNorm-ed separately into ikn [T][128] before this.
__global__ void k_kv_append(const float* __restrict__ proj, int ldp, int qw, const float* __restrict__ ikn, __half* __restrict__ kc,
                            __half* __restrict__ vc, __half* __restrict__ ic, KvMap km) {
    const int t = blockIdx.x;
    const float* p = proj + (size_t) t * ldp;
    const size_t ph = km.phys(km.sl(t), km.pos(t));
    if (km.bank.end) {
        const int i = threadIdx.x, r = ph % KV_PAGE;
        auto quant = [&](float x, int8_t* q, __half* d) {
            const __half dh = __float2half(warp_max(fabsf(x)) / 127.f);
            const float dq = __half2float(dh);
            q[i] = (int8_t)max(-127, min(127, __float2int_rn(dq > 0.f ? x / dq : 0.f)));
            if (!(i & 31)) d[i >> 5] = dh;
        };
        ValueBlock* v = km.bank.data(ph / KV_PAGE);
        quant(p[qw+i], v->k[r], v->kd[r]);
        quant(p[qw+MQA_D+i], v->v[r], v->vd[r]);
        if (i < IDX_D) {
            IndexBlock* b = km.bank.index(ph / KV_PAGE);
            quant(ikn[t*IDX_D+i], b->iq[r], b->id[r]);
        }
        return;
    }
    if (km.kq) {   // blockDim == MQA_D: one value per thread, a warp per 32-value block
        const int i = threadIdx.x;
        auto q8 = [&](float x, int8_t* q, __half* d, int n) {
            const float am = warp_max(fabsf(x));
            const __half dh = __float2half(am / 127.f);
            const float dq = __half2float(dh);
            q[ph * n + i] = (int8_t) max(-127, min(127, __float2int_rn(dq > 0.f ? x / dq : 0.f)));
            if ((i & 31) == 0) d[ph * (n / 32) + (i >> 5)] = dh;
        };
        q8(p[qw + i], km.kq, km.kd, MQA_D);
        q8(p[qw + MQA_D + i], km.vq, km.vd, MQA_D);
        if (i < IDX_D) q8(ikn[t * IDX_D + i], km.iq8, km.idd, IDX_D);
        return;
    }
    for (int i = threadIdx.x; i < MQA_D; i += blockDim.x) {
        kc[ph * MQA_D + i] = __float2half(p[qw + i]);
        vc[ph * MQA_D + i] = __float2half(p[qw + MQA_D + i]);
    }
    for (int i = threadIdx.x; i < IDX_D; i += blockDim.x) ic[ph * IDX_D + i] = __float2half(ikn[t * IDX_D + i]);
}

// indexer scores for row t over positions p <= pos0 + t: sum_h relu(q_h . k_p) * w_h  (iq [T][4*128], iw [T][4] prescaled)
__global__ void k_idx_scores(const float* __restrict__ iq, const float* __restrict__ iw, int ldw, float wscale,
                             const __half* __restrict__ ic, float* __restrict__ sc, int ld_sc, KvMap km) {
    const int t = blockIdx.y;
    const int n = km.pos(t) + 1;
    __shared__ float qs[IDX_H * IDX_D];
    __shared__ float ws[IDX_H];
    for (int i = threadIdx.x; i < IDX_H * IDX_D; i += blockDim.x) qs[i] = iq[(size_t) t * IDX_H * IDX_D + i];
    if (threadIdx.x < IDX_H) ws[threadIdx.x] = iw[(size_t) t * ldw + threadIdx.x] * wscale;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= n) return;
    const size_t ph = km.phys(km.sl(t), p);
    float2 kk0, kk1;
    if (km.bank.end || km.iq8) {
        const char2 a = *reinterpret_cast<const char2*>(km.idx(ph) + 2 * lane);
        const char2 b = *reinterpret_cast<const char2*>(km.idx(ph) + 64 + 2 * lane);
        const float d0 = __half2float(km.scale(ph)[(lane >> 4)]), d1 = __half2float(km.scale(ph)[2 + (lane >> 4)]);
        kk0 = make_float2(a.x * d0, a.y * d0); kk1 = make_float2(b.x * d1, b.y * d1);
    } else {
        const __half2* kr = reinterpret_cast<const __half2*>(ic + ph * IDX_D);
        kk0 = __half22float2(kr[lane]); kk1 = __half22float2(kr[lane + 32]);
    }
    float score = 0.f;
#pragma unroll
    for (int h = 0; h < IDX_H; ++h) {
        const float* qh = qs + h * IDX_D;
        float d = qh[2 * lane] * kk0.x + qh[2 * lane + 1] * kk0.y + qh[64 + 2 * lane] * kk1.x + qh[64 + 2 * lane + 1] * kk1.y;
        d = warp_sum(d);
        score += fmaxf(d, 0.f) * ws[h];
    }
    if (lane == 0) sc[(size_t) t * ld_sc + p] = score;
}

// top-IDX_TOPK positions of each score row (n = pos0 + t + 1 > IDX_TOPK): a radix select of the float bits, then the
// list of chosen positions (ascending) into sel[t][IDX_TOPK].  Ties at the threshold are taken by lowest position.
// One block of 1024 per row.
__device__ __forceinline__ uint32_t f2key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void k_idx_topk(const float* __restrict__ sc, int ld_sc, int* __restrict__ sel, int pos0, const int* __restrict__ rpos) {
    const int t = blockIdx.x;
    const int n = (rpos ? rpos[t] : pos0 + t) + 1;
    const float* s = sc + (size_t) t * ld_sc;
    int* out = sel + (size_t) t * IDX_TOPK;
    if (n <= IDX_TOPK) {   // the row keeps every position
        for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = i;
        return;
    }
    __shared__ unsigned hist[256];
    __shared__ int wc[32], ec[32], count, needed;
    const unsigned lane=threadIdx.x & 31, warp=threadIdx.x >> 5;
    unsigned prefix=0, mask=0;
    int need=IDX_TOPK;
    for (int shift=24; shift>=0; shift-=8) {
        if (threadIdx.x < 256) hist[threadIdx.x]=0;
        __syncthreads();
        for (int p=threadIdx.x; p<n; p+=1024) {
            unsigned key=f2key(s[p]);
            if ((key & mask)==prefix) atomicAdd(&hist[(key>>shift)&255],1u);
        }
        __syncthreads();
        // Warp 0 scans eight bins per lane, high bins first.
        if (!warp) {
            int sum=0;
            #pragma unroll
            for(int j=0;j<8;++j) sum+=hist[255-8*lane-j];
            int cum=sum;
            for(int d=1;d<32;d<<=1) {
                int a=__shfl_up_sync(0xffffffffu,cum,d);
                if (lane>=d) cum+=a;
            }
            if (cum>=need && cum-sum<need) {
                int k=need-(cum-sum), bin=255-8*lane;
                while ((int)hist[bin]<k) k-=hist[bin--];
                count=bin; needed=k;
            }
        }
        __syncthreads();
        prefix |= (unsigned)count << shift;
        need=needed;
        mask |= 255u << shift;
        __syncthreads();
    }
    // Maintain original position order, including ties at the threshold.
    if (!threadIdx.x) { count=0; needed=need; }
    __syncthreads();
    for (int start=0; start<n; start+=1024) {
        int p=start+threadIdx.x;
        unsigned key=p<n ? f2key(s[p]) : 0;
        bool gt=p<n && key>prefix, eq=p<n && key==prefix;
        unsigned gm=__ballot_sync(0xffffffffu,gt), em=__ballot_sync(0xffffffffu,eq);
        if (!lane) { wc[warp]=__popc(gm); ec[warp]=__popc(em); }
        __syncthreads();
        if (!warp) {
            int g=wc[lane], e=ec[lane], a=g, b=e;
            for(int d=1;d<32;d<<=1) {
                int x=__shfl_up_sync(0xffffffffu,g,d), y=__shfl_up_sync(0xffffffffu,e,d);
                if (lane>=d) { g+=x; e+=y; }
            }
            wc[lane]=g-a; ec[lane]=e-b;
        }
        __syncthreads();
        int g=wc[warp]+__popc(gm & ((1u<<lane)-1)), e=ec[warp]+__popc(em & ((1u<<lane)-1));
        int left=needed, offset=count;
        if (gt || (eq && e<left)) out[offset+g+min(e,left)]=p;
        __syncthreads();
        if (threadIdx.x==1023) { count=offset+g+gt+min(e+eq,left); needed=max(0,left-e-eq); }
        __syncthreads();
    }
}

// Fast Q8_0 dp4a indexer scores (sm_86 native __dp4a): reads each 128B key + 4 fp16 scales ONCE for all T rows.
// Caller guarantees all T rows share km.sl(0).
template <int T_MAX>
__global__ void __launch_bounds__(256) k_idx_scores_dp4a(
    const float* __restrict__ iq, const float* __restrict__ iw, int ldw, float wscale,
    float* __restrict__ sc, int ld_sc, KvMap km, int n_max, int nr_act) {
    __shared__ int q4[T_MAX][IDX_H][IDX_D / 4];
    __shared__ float qd[T_MAX][IDX_H][IDX_D / 32];
    __shared__ float ws[T_MAX][IDX_H];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nqb = nr_act * IDX_H * (IDX_D / 32);
    for (int qb = warp; qb < nqb; qb += 8) {
        const int t = qb / (IDX_H * 4), r = qb % (IDX_H * 4), h = r >> 2, blk = r & 3;
        const float v = iq[((size_t) t * IDX_H + h) * IDX_D + blk * 32 + lane];
        const float m = warp_max(fabsf(v));
        const float inv = m > 0.f ? 127.f / m : 0.f;
        const int8_t qv = (int8_t) __float2int_rn(v * inv);
        const unsigned u0 = (uint8_t) qv;
        const unsigned p = u0 | (__shfl_down_sync(0xffffffffu, u0, 1) << 8)
                              | (__shfl_down_sync(0xffffffffu, u0, 2) << 16)
                              | (__shfl_down_sync(0xffffffffu, u0, 3) << 24);
        if ((lane & 3) == 0) q4[t][h][blk * 8 + (lane >> 2)] = (int) p;
        if (lane == 0) qd[t][h][blk] = m * (1.f / 127.f);
    }
    if (tid < nr_act * IDX_H) {
        const int t = tid / IDX_H, h = tid % IDX_H;
        ws[t][h] = iw[(size_t) t * ldw + h] * wscale;
    }
    __syncthreads();
    const int sub = tid & 7;   // 8 lanes/key (16B/lane = 128B key coalesced)
    const int p = blockIdx.x * 32 + (tid >> 3);
    if (p >= n_max) return;
    const size_t ph = km.phys(km.sl(0), p);
    const int4 v = __ldg(reinterpret_cast<const int4*>(km.idx(ph)) + sub);
    const float d = __half2float(__ldg(km.scale(ph) + (sub >> 1)));
    const int off = sub * 4;
#pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < nr_act && p <= km.pos(t)) {
            float score = 0.f;
#pragma unroll
            for (int h = 0; h < IDX_H; ++h) {
                int s = 0;
                s = __dp4a(v.x, q4[t][h][off + 0], s);
                s = __dp4a(v.y, q4[t][h][off + 1], s);
                s = __dp4a(v.z, q4[t][h][off + 2], s);
                s = __dp4a(v.w, q4[t][h][off + 3], s);
                float dot = (float) s * d * qd[t][h][sub >> 1];
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                score += fmaxf(dot, 0.f) * ws[t][h];
            }
            if (!sub) sc[(size_t) t * ld_sc + p] = score;
        }
    }
}

// Multi-block exact radix top-IDX_TOPK (5x faster at 256K, 0 mismatches vs k_idx_topk).
__global__ void k_topk_hist_pass(const float* __restrict__ sc, int ld_sc, int pos0, const int* __restrict__ rpos,
                                 const uint32_t* __restrict__ state, uint32_t* __restrict__ ghist, int shift) {
    const int t = blockIdx.y;
    const int n = (rpos ? rpos[t] : pos0 + t) + 1;
    if (n <= IDX_TOPK) return;
    const uint32_t prefix = (shift == 24) ? 0u : state[t * 4 + 0];
    const uint32_t mask   = (shift == 24) ? 0u : state[t * 4 + 1];
    __shared__ uint32_t lhist[256];
    if (threadIdx.x < 256) lhist[threadIdx.x] = 0;
    __syncthreads();
    const float4* s4 = reinterpret_cast<const float4*>(sc + (size_t) t * ld_sc);
    const int n4 = n >> 2;
    const int stride = gridDim.x * blockDim.x;
    for (int p4 = blockIdx.x * blockDim.x + threadIdx.x; p4 < n4; p4 += stride) {
        const float4 v = s4[p4];
        const unsigned k0 = f2key(v.x), k1 = f2key(v.y), k2 = f2key(v.z), k3 = f2key(v.w);
        if ((k0 & mask) == prefix) atomicAdd(&lhist[(k0 >> shift) & 255], 1u);
        if ((k1 & mask) == prefix) atomicAdd(&lhist[(k1 >> shift) & 255], 1u);
        if ((k2 & mask) == prefix) atomicAdd(&lhist[(k2 >> shift) & 255], 1u);
        if ((k3 & mask) == prefix) atomicAdd(&lhist[(k3 >> shift) & 255], 1u);
    }
    if (blockIdx.x == 0) {
        const int p = (n4 << 2) + threadIdx.x;
        if (p < n) {
            const unsigned k = f2key(sc[(size_t) t * ld_sc + p]);
            if ((k & mask) == prefix) atomicAdd(&lhist[(k >> shift) & 255], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 256 && lhist[threadIdx.x]) atomicAdd(&ghist[t * 256 + threadIdx.x], lhist[threadIdx.x]);
}

__global__ void k_topk_pick_bin(uint32_t* __restrict__ ghist, uint32_t* __restrict__ state, int shift,
                                uint32_t* __restrict__ gcnt = nullptr, uint32_t* __restrict__ eq_cnt = nullptr) {
    const int t = blockIdx.x, lane = threadIdx.x;
    uint32_t* h = ghist + t * 256;
    const uint32_t prefix = (shift == 24) ? 0u : state[t * 4 + 0];
    const uint32_t mask   = (shift == 24) ? 0u : state[t * 4 + 1];
    const int need        = (shift == 24) ? IDX_TOPK : (int) state[t * 4 + 2];
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += (int) h[255 - 8 * lane - j];
    int cum = sum;
    for (int d = 1; d < 32; d <<= 1) {
        int a = __shfl_up_sync(0xffffffffu, cum, d);
        if (lane >= d) cum += a;
    }
    if (cum >= need && cum - sum < need) {
        int k = need - (cum - sum), bin = 255 - 8 * lane;
        while ((int) h[bin] < k) k -= (int) h[bin--];
        state[t * 4 + 0] = prefix | ((uint32_t) bin << shift);
        state[t * 4 + 1] = mask | (255u << shift);
        state[t * 4 + 2] = (uint32_t) k;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) h[255 - 8 * lane - j] = 0;
    if (shift == 0 && lane == 0) {
        state[t * 4 + 3] = 0;
        if (gcnt) gcnt[t] = 0;
        if (eq_cnt) eq_cnt[t] = 0;
    }
}

// 3-pass exact 32-bit radix (11+11+10 bits): saves 1 full score-buffer VRAM sweep (-20% bandwidth vs 4-pass 8-bit).
template <int BITS>
__global__ void k_topk_hist_pass3(const float* __restrict__ sc, int ld_sc, int pos0, const int* __restrict__ rpos,
                                  const uint32_t* __restrict__ state, uint32_t* __restrict__ ghist, int shift) {
    constexpr int NB = 1 << BITS;
    constexpr unsigned BM = NB - 1;
    const int t = blockIdx.y;
    const int n = (rpos ? rpos[t] : pos0 + t) + 1;
    if (n <= IDX_TOPK) return;
    const uint32_t prefix = (shift == 21) ? 0u : state[t * 4 + 0];
    const uint32_t mask   = (shift == 21) ? 0u : state[t * 4 + 1];
    __shared__ uint32_t lhist[NB];
    for (int i = threadIdx.x; i < NB; i += blockDim.x) lhist[i] = 0;
    __syncthreads();
    const float4* s4 = reinterpret_cast<const float4*>(sc + (size_t) t * ld_sc);
    const int n4 = n >> 2;
    const int stride = gridDim.x * blockDim.x;
    for (int p4 = blockIdx.x * blockDim.x + threadIdx.x; p4 < n4; p4 += stride) {
        const float4 v = s4[p4];
        const unsigned k0 = f2key(v.x), k1 = f2key(v.y), k2 = f2key(v.z), k3 = f2key(v.w);
        if ((k0 & mask) == prefix) atomicAdd(&lhist[(k0 >> shift) & BM], 1u);
        if ((k1 & mask) == prefix) atomicAdd(&lhist[(k1 >> shift) & BM], 1u);
        if ((k2 & mask) == prefix) atomicAdd(&lhist[(k2 >> shift) & BM], 1u);
        if ((k3 & mask) == prefix) atomicAdd(&lhist[(k3 >> shift) & BM], 1u);
    }
    if (blockIdx.x == 0) {
        const int p = (n4 << 2) + threadIdx.x;
        if (p < n) {
            const unsigned k = f2key(sc[(size_t) t * ld_sc + p]);
            if ((k & mask) == prefix) atomicAdd(&lhist[(k >> shift) & BM], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < NB; i += blockDim.x)
        if (lhist[i]) atomicAdd(&ghist[(size_t) t * 2048 + i], lhist[i]);
}

template <int BITS>
__global__ void k_topk_pick_bin3(uint32_t* __restrict__ ghist, uint32_t* __restrict__ state, int shift,
                                 uint32_t* __restrict__ gcnt = nullptr, uint32_t* __restrict__ eq_cnt = nullptr) {
    constexpr int NB = 1 << BITS;
    constexpr int BPL = NB / 32;
    constexpr unsigned BM = NB - 1;
    const int t = blockIdx.x, lane = threadIdx.x;
    uint32_t* h = ghist + (size_t) t * 2048;
    const uint32_t prefix = (shift == 21) ? 0u : state[t * 4 + 0];
    const uint32_t mask   = (shift == 21) ? 0u : state[t * 4 + 1];
    const int need        = (shift == 21) ? IDX_TOPK : (int) state[t * 4 + 2];
    int sum = 0;
#pragma unroll
    for (int j = 0; j < BPL; ++j) sum += (int) h[NB - 1 - BPL * lane - j];
    int cum = sum;
    for (int d = 1; d < 32; d <<= 1) {
        int a = __shfl_up_sync(0xffffffffu, cum, d);
        if (lane >= d) cum += a;
    }
    if (cum >= need && cum - sum < need) {
        int k = need - (cum - sum), bin = NB - 1 - BPL * lane;
        while ((int) h[bin] < k) k -= (int) h[bin--];
        state[t * 4 + 0] = prefix | ((uint32_t) bin << shift);
        state[t * 4 + 1] = mask | (BM << shift);
        state[t * 4 + 2] = (uint32_t) k;
    }
#pragma unroll
    for (int j = 0; j < BPL; ++j) h[NB - 1 - BPL * lane - j] = 0;
    if (shift == 0 && lane == 0) {
        state[t * 4 + 3] = 0;
        if (gcnt) gcnt[t] = 0;
        if (eq_cnt) eq_cnt[t] = 0;
    }
}

__global__ void k_topk_gather_mb(const float* __restrict__ sc, int ld_sc, int pos0, const int* __restrict__ rpos,
                                 const uint32_t* __restrict__ state, int* __restrict__ sel,
                                 uint32_t* __restrict__ gcnt, int* __restrict__ eq_buf, uint32_t* __restrict__ eq_cnt, int eq_cap) {
    const int t = blockIdx.y;
    const int n = (rpos ? rpos[t] : pos0 + t) + 1;
    if (n <= IDX_TOPK) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            sel[(size_t) t * IDX_TOPK + i] = i;
        return;
    }
    const uint32_t prefix = state[t * 4 + 0];
    const float4* s4 = reinterpret_cast<const float4*>(sc + (size_t) t * ld_sc);
    const int n4 = n >> 2;
    const int stride = gridDim.x * blockDim.x;
    for (int p4 = blockIdx.x * blockDim.x + threadIdx.x; p4 < n4; p4 += stride) {
        const float4 v = s4[p4];
        const unsigned k[4] = {f2key(v.x), f2key(v.y), f2key(v.z), f2key(v.w)};
        const int b = p4 << 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (k[j] > prefix) {
                const uint32_t gi = atomicAdd(&gcnt[t], 1u);
                if (gi < (uint32_t) IDX_TOPK) sel[(size_t) t * IDX_TOPK + gi] = b + j;
            } else if (k[j] == prefix) {
                const uint32_t ei = atomicAdd(&eq_cnt[t], 1u);
                if (ei < (uint32_t) eq_cap) eq_buf[(size_t) t * eq_cap + ei] = b + j;
            }
        }
    }
    if (blockIdx.x == 0) {
        const int p = (n4 << 2) + threadIdx.x;
        if (p < n) {
            const unsigned k = f2key(sc[(size_t) t * ld_sc + p]);
            if (k > prefix) {
                const uint32_t gi = atomicAdd(&gcnt[t], 1u);
                if (gi < (uint32_t) IDX_TOPK) sel[(size_t) t * IDX_TOPK + gi] = p;
            } else if (k == prefix) {
                const uint32_t ei = atomicAdd(&eq_cnt[t], 1u);
                if (ei < (uint32_t) eq_cap) eq_buf[(size_t) t * eq_cap + ei] = p;
            }
        }
    }
}

__device__ __forceinline__ void nc_bitonic_sort_2048(int* arr, int tid) {
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool up = ((tid & k) == 0);
                const int a = arr[tid], b = arr[ixj];
                if ((a > b) == up) { arr[tid] = b; arr[ixj] = a; }
            }
            const int t2 = tid + 1024;
            const int ixj2 = t2 ^ j;
            if (ixj2 > t2) {
                const bool up = ((t2 & k) == 0);
                const int a = arr[t2], b = arr[ixj2];
                if ((a > b) == up) { arr[t2] = b; arr[ixj2] = a; }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(1024) k_topk_finalize(
    const float* __restrict__ sc, int ld_sc, int pos0, const int* __restrict__ rpos,
    const uint32_t* __restrict__ state, int* __restrict__ sel,
    const uint32_t* __restrict__ gcnt, int* __restrict__ eq_buf, const uint32_t* __restrict__ eq_cnt, int eq_cap) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int n = (rpos ? rpos[t] : pos0 + t) + 1;
    if (n <= IDX_TOPK) return;
    __shared__ int arr[2048];
    const int gc = min((int) gcnt[t], IDX_TOPK);
    const int need = IDX_TOPK - gc;
    const int ec = (int) eq_cnt[t];
    int* out = sel + (size_t) t * IDX_TOPK;
    for (int i = tid; i < gc; i += 1024) arr[i] = out[i];
    if (need > 0) {
        if (ec <= eq_cap && ec == need) {
            const int* eq = eq_buf + (size_t) t * eq_cap;
            for (int i = tid; i < need; i += 1024) arr[gc + i] = eq[i];
        } else if (ec <= eq_cap && ec <= 256) {
            const int* eq = eq_buf + (size_t) t * eq_cap;
            for (int i = tid; i < ec; i += 1024) {
                const int pi = eq[i];
                int rank = 0;
                for (int j = 0; j < ec; ++j) if (eq[j] < pi) ++rank;
                if (rank < need) arr[gc + rank] = pi;
            }
        } else {
            const uint32_t prefix = state[t * 4 + 0];
            const float* s = sc + (size_t) t * ld_sc;
            const unsigned lane = tid & 31, warp = tid >> 5;
            __shared__ int wc[32], done_cnt;
            if (tid == 0) done_cnt = 0;
            __syncthreads();
            for (int start = 0; start < n; start += 1024) {
                const int p = start + tid;
                const bool eqp = p < n && f2key(s[p]) == prefix;
                const unsigned em = __ballot_sync(0xffffffffu, eqp);
                if (!lane) wc[warp] = __popc(em);
                __syncthreads();
                if (!warp) {
                    int e = wc[lane], b = e;
                    for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffffu, e, d); if (lane >= d) e += y; }
                    wc[lane] = e - b;
                }
                __syncthreads();
                const int ep = wc[warp] + __popc(em & ((1u << lane) - 1));
                const int cur = done_cnt;
                if (eqp && cur + ep < need) arr[gc + cur + ep] = p;
                __syncthreads();
                if (tid == 1023) done_cnt = cur + wc[31] + __popc(em);
                __syncthreads();
                if (done_cnt >= need) break;
            }
        }
    }
    __syncthreads();
    nc_bitonic_sort_2048(arr, tid);
    for (int i = tid; i < 2048; i += 1024) out[i] = arr[i];
}

// One copy per layer and prompt chunk. Avoid repeatedly fetching the same
// sparse host rows for thousands of query rows. Reuse the GDP scan workspace.
__global__ void k_stage_pages(KvMap km, ValueBlock* scratch) {
    const int pg = km.phys(km.slot, blockIdx.x * KV_PAGE) / KV_PAGE;
    const uint4* in = reinterpret_cast<const uint4*>(km.bank.data(pg));
    uint4* out = reinterpret_cast<uint4*>(scratch + blockIdx.x);
    for (int j=threadIdx.x; j<sizeof(ValueBlock)/16; j+=blockDim.x) out[j] = in[j];
}
__global__ void k_bank_park(Banks b, const int* pages, Q8Page* blob, bool save) {
    const int pg = pages[blockIdx.x];
    auto move = [&](void* device, void* host, int n) {
        uint4* d = static_cast<uint4*>(device);
        uint4* h = static_cast<uint4*>(host);
        for (int i=threadIdx.x; i<n/16; i+=blockDim.x) {
            if (save) h[i]=d[i]; else d[i]=h[i];
        }
    };
    move(b.index(pg), &blob[blockIdx.x].index, sizeof(IndexBlock));
    move(b.data(pg), &blob[blockIdx.x].data, sizeof(ValueBlock));
}

// Fetch the selected rows once in coalesced 256-byte reads. This avoids
// many separate PCIe requests for the same host scales and values.
__global__ void k_sparse_pages(KvMap km, const int* sel) {
    int t=blockIdx.y, i=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
    if (i>=min(km.pos(t)+1,IDX_TOPK)) return;
    int p=km.phys(km.sl(t),sel ? sel[t*IDX_TOPK+i] : i);
    ValueBlock* a=km.bank.data(p/KV_PAGE);
    ValueBlock* b=km.bank.sparse+(t*IDX_TOPK+i)/KV_PAGE;
    int r=p%KV_PAGE,j=i%KV_PAGE;
    reinterpret_cast<uint2*>(b->k[j])[lane]=reinterpret_cast<uint2*>(a->k[r])[lane];
    reinterpret_cast<uint2*>(b->v[j])[lane]=reinterpret_cast<uint2*>(a->v[r])[lane];
    if (lane<2) {
        reinterpret_cast<uint2*>(b->kd[j])[lane]=reinterpret_cast<uint2*>(a->kd[r])[lane];
        reinterpret_cast<uint2*>(b->vd[j])[lane]=reinterpret_cast<uint2*>(a->vd[r])[lane];
    }
}

// attention, split over chunks of positions: grid (nchunk, T), 256 threads, HQ = this card's q heads.  Row t attends to
// positions sel[t][0..2048) (the indexer's top-k, when sel != nullptr) or 0..pos0+t (dense).  Partial results per chunk:
// pm/pl [T][nchunk][HQ], po [T][nchunk][HQ][256].  q = proj[t][0 .. HQ*256).
constexpr int ATT_CH = 128;
template <int HQ>
__global__ void k_attn_part(const float* __restrict__ proj, int ldp, const __half* __restrict__ kc, const __half* __restrict__ vc,
                            const int* __restrict__ sel, KvMap km, float* __restrict__ pm, float* __restrict__ pl,
                            float* __restrict__ po, int nchunk) {
    const int t = blockIdx.y, c = blockIdx.x;
    const int n = sel ? min(IDX_TOPK, km.pos(t) + 1) : km.pos(t) + 1;
    const int rs = km.sl(t);
    const int p0 = c * ATT_CH;
    __shared__ float qsm[HQ * MQA_D];
    __shared__ float s[HQ][ATT_CH];
    __shared__ int pos[ATT_CH];
    __shared__ float mh[HQ], lh[HQ];
    const size_t pidx = ((size_t) t * nchunk + c) * HQ;
    if (p0 >= n) {
        if (threadIdx.x < HQ) { pm[pidx + threadIdx.x] = -INFINITY; pl[pidx + threadIdx.x] = 0.f; }
        return;
    }
    const int cnt = min(ATT_CH, n - p0);
    for (int i = threadIdx.x; i < HQ * MQA_D; i += blockDim.x) qsm[i] = proj[(size_t) t * ldp + i];
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
        const int p = sel ? sel[(size_t)t * IDX_TOPK + p0 + i] : p0 + i;
        pos[i] = km.bank.sparse ? t*IDX_TOPK+p0+i : km.bank.staged ? p : (int)km.phys(rs,p);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int i = w; i < cnt; i += 8) {
        float2 kk[4];
        if (km.bank.end || km.kq) {
            const int p = pos[i];
            const ValueBlock* b = km.bank.end ? km.values(p) : nullptr;
            const int8_t* kr = b ? b->k[p % KV_PAGE] : km.kq + (size_t)p * MQA_D;
            const __half* dr = b ? b->kd[p % KV_PAGE] : km.kd + (size_t)p * (MQA_D / 32);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int e = 2 * (lane + 32 * u);
                const char2 c2 = *reinterpret_cast<const char2*>(kr + e);
                const float dd = __half2float(dr[e >> 5]);
                kk[u] = make_float2(c2.x * dd, c2.y * dd);
            }
        } else {
            const __half2* kr = reinterpret_cast<const __half2*>(kc + (size_t) pos[i] * MQA_D);
#pragma unroll
            for (int u = 0; u < 4; ++u) kk[u] = __half22float2(kr[lane + 32 * u]);
        }
#pragma unroll
        for (int h = 0; h < HQ; ++h) {
            const float* qh = qsm + h * MQA_D;
            float d = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) d += qh[2 * (lane + 32 * u)] * kk[u].x + qh[2 * (lane + 32 * u) + 1] * kk[u].y;
            d = warp_sum(d);
            if (lane == 0) s[h][i] = d * (1.f / 16.f);
        }
    }
    __syncthreads();
    for (int h = w; h < HQ; h += 8) {
        float m = -INFINITY;
        for (int i = lane; i < cnt; i += 32) m = fmaxf(m, s[h][i]);
        m = warp_max(m);
        float l = 0.f;
        for (int i = lane; i < cnt; i += 32) { const float e = expf(s[h][i] - m); s[h][i] = e; l += e; }
        l = warp_sum(l);
        if (lane == 0) { mh[h] = m; lh[h] = l; }
    }
    __syncthreads();
    const int d = threadIdx.x;   // blockDim == 256 == MQA_D
    float o[HQ];
#pragma unroll
    for (int h = 0; h < HQ; ++h) o[h] = 0.f;
    for (int i = 0; i < cnt; ++i) {
        const int p = pos[i];
        const ValueBlock* b = km.bank.end ? km.values(p) : nullptr;
        const float vv = b ? (float)b->v[p % KV_PAGE][d] * __half2float(b->vd[p % KV_PAGE][d >> 5]) : km.vq ? (float) km.vq[(size_t) pos[i] * MQA_D + d] * __half2float(km.vd[(size_t) pos[i] * (MQA_D / 32) + (d >> 5)])
                               : __half2float(vc[(size_t) pos[i] * MQA_D + d]);
#pragma unroll
        for (int h = 0; h < HQ; ++h) o[h] += s[h][i] * vv;
    }
#pragma unroll
    for (int h = 0; h < HQ; ++h) po[(pidx + h) * MQA_D + d] = o[h];
    if (threadIdx.x < HQ) { pm[pidx + threadIdx.x] = mh[threadIdx.x]; pl[pidx + threadIdx.x] = lh[threadIdx.x]; }
}

// merge the chunks: out[t][h*256 + d]; grid (HQ, T), 256 threads
__global__ void k_attn_merge(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
                             float* __restrict__ out, int nchunk, int HQ, int8_t* __restrict__ xq = nullptr, float* __restrict__ xd = nullptr) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    float m = -INFINITY;
    for (int c = 0; c < nchunk; ++c) m = fmaxf(m, pm[((size_t) t * nchunk + c) * HQ + h]);
    float l = 0.f, o = 0.f;
    for (int c = 0; c < nchunk; ++c) {
        const size_t i = ((size_t) t * nchunk + c) * HQ + h;
        const float mc = pm[i];
        if (mc == -INFINITY) continue;
        const float f = expf(mc - m);
        l += pl[i] * f;
        o += po[i * MQA_D + d] * f;
    }
    const float val = o / l;
    out[(size_t) t * HQ * MQA_D + h * MQA_D + d] = val;
    if (xq) {
        float sc;
        xq[(size_t) t * HQ * MQA_D + h * MQA_D + d] = q8_lane(val, sc);
        if ((d & 31) == 0) xd[(size_t) t * (HQ * (MQA_D >> 5)) + h * (MQA_D >> 5) + (d >> 5)] = sc;
    }
}

// ------------------------------------------------------------------------------------------------------------ exchange
// Each participant (card g, or the CPU) writes its partial rows into host-mapped memory and raises its flag; every card
// then sums the partials in participant order 0, 1, .., G-1 (+ the CPU's latent part), so all cards hold the same bits.
struct Xchg {
    float* buf;                  // host mapped [slots][MAX_CARDS + 1][xcap] floats
    volatile uint32_t* flag;     // host mapped [slots][MAX_CARDS + 1]
    int xcap;
};

// write own rows (T x W floats from dev, row stride ld; W, ld % 4 == 0) into the participant's slot, then the flag
__global__ void k_x_put(Xchg x, int slot, int part, const float* __restrict__ src, int ld, int W, int T, uint32_t epoch) {
    float4* dst = reinterpret_cast<float4*>(x.buf + ((size_t) slot * (MAX_CARDS + 1) + part) * x.xcap);
    const int W4 = W / 4;
    for (int i = threadIdx.x; i < W4 * T; i += blockDim.x) {
        const int t = i / W4, c = (i - t * W4) * 4;
        dst[i] = *reinterpret_cast<const float4*>(src + (size_t) t * ld + c);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) x.flag[slot * (MAX_CARDS + 1) + part] = epoch;
}

// wait for the G cards (and the CPU when cpu_w > 0), then dst[t][c] = sum over cards (own from src) [+ cpu for c >= cpu_c0],
// summed in participant order so every card holds the same bits.  Thread g polls participant g; every host read is a
// 16-byte load and a thread issues all of its loads before summing (one PCIe round trip).  W, ld, ldd, cpu_c0 % 4 == 0.
__global__ void k_x_get(Xchg x, int slot, int G, int self, const float* __restrict__ src, int ld, float* __restrict__ dst,
                        int ldd, int W, int T, int cpu_c0, int cpu_w, uint32_t epoch) {
    const int g = threadIdx.x;
    if (g <= G && g != self && !(g == G && cpu_w == 0)) {
        const int part = g == G ? MAX_CARDS : g;
        while (x.flag[slot * (MAX_CARDS + 1) + part] != epoch) { }
        __threadfence_system();
    }
    __syncthreads();
    const int W4 = W / 4;
    const float* base = x.buf + (size_t) slot * (MAX_CARDS + 1) * x.xcap;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < W4 * T; i += gridDim.x * blockDim.x) {
        const int t = i / W4, c = (i - t * W4) * 4;
        float4 v[MAX_CARDS];
#pragma unroll
        for (int p = 0; p < MAX_CARDS; ++p)
            if (p < G) v[p] = p == self ? *reinterpret_cast<const float4*>(src + (size_t) t * ld + c)
                                        : __ldcv(reinterpret_cast<const float4*>(base + (size_t) p * x.xcap) + i);
        const bool cp = cpu_w > 0 && c >= cpu_c0 && c < cpu_c0 + cpu_w;
        float4 vc = make_float4(0.f, 0.f, 0.f, 0.f);
        if (cp) vc = __ldcv(reinterpret_cast<const float4*>(base + (size_t) MAX_CARDS * x.xcap + t * cpu_w + (c - cpu_c0)));
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int p = 0; p < MAX_CARDS; ++p)
            if (p < G) { s.x += v[p].x; s.y += v[p].y; s.z += v[p].z; s.w += v[p].w; }
        if (cp) { s.x += vc.x; s.y += vc.y; s.z += vc.z; s.w += vc.w; }
        *reinterpret_cast<float4*>(dst + (size_t) t * ldd + c) = s;
    }
}

// fused single-block put + wait + get for small decode T (eliminates inter-kernel launch gap & 228 launches/forward)
__global__ void __launch_bounds__(1024) k_x_put_get(Xchg x, int slot, int G, int self, const float* __restrict__ src, int ld,
                                                      float* __restrict__ dst, int ldd, int W, int T, int cpu_c0, int cpu_w, uint32_t epoch) {
    float4* pdst = reinterpret_cast<float4*>(x.buf + ((size_t) slot * (MAX_CARDS + 1) + self) * x.xcap);
    const int W4 = W / 4;
    for (int i = threadIdx.x; i < W4 * T; i += blockDim.x) {
        const int t = i / W4, c = (i - t * W4) * 4;
        pdst[i] = *reinterpret_cast<const float4*>(src + (size_t) t * ld + c);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) x.flag[slot * (MAX_CARDS + 1) + self] = epoch;
    const int g = threadIdx.x;
    if (g <= G && g != self && !(g == G && cpu_w == 0)) {
        const int part = g == G ? MAX_CARDS : g;
        while (x.flag[slot * (MAX_CARDS + 1) + part] != epoch) { }
        __threadfence_system();
    }
    __syncthreads();
    const float* base = x.buf + (size_t) slot * (MAX_CARDS + 1) * x.xcap;
    for (int i = threadIdx.x; i < W4 * T; i += blockDim.x) {
        const int t = i / W4, c = (i - t * W4) * 4;
        float4 v[MAX_CARDS];
#pragma unroll
        for (int p = 0; p < MAX_CARDS; ++p)
            if (p < G) v[p] = p == self ? *reinterpret_cast<const float4*>(src + (size_t) t * ld + c)
                                        : __ldcv(reinterpret_cast<const float4*>(base + (size_t) p * x.xcap) + i);
        const bool cp = cpu_w > 0 && c >= cpu_c0 && c < cpu_c0 + cpu_w;
        float4 vc = make_float4(0.f, 0.f, 0.f, 0.f);
        if (cp) vc = __ldcv(reinterpret_cast<const float4*>(base + (size_t) MAX_CARDS * x.xcap + t * cpu_w + (c - cpu_c0)));
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int p = 0; p < MAX_CARDS; ++p)
            if (p < G) { s.x += v[p].x; s.y += v[p].y; s.z += v[p].z; s.w += v[p].w; }
        if (cp) { s.x += vc.x; s.y += vc.y; s.z += vc.z; s.w += vc.w; }
        *reinterpret_cast<float4*>(dst + (size_t) t * ldd + c) = s;
    }
}

// Three cards, one thread per float4 column. Issue the two remote reads
// together and add in card order, with the CPU contribution last.
template<int W, int LD, bool CPU>
__global__ void __launch_bounds__(W / 4) k_x_three(Xchg x, int slot, int self, const float* __restrict__ src,
                                                    float* __restrict__ dst, int T, uint32_t epoch) {
    const int col = threadIdx.x, p = slot * (MAX_CARDS + 1);
    auto* flag = x.flag + p;
    auto* base = x.buf + (size_t) p * x.xcap;
    auto* mine = reinterpret_cast<float4*>(base + (size_t) self * x.xcap);
    const auto* local = reinterpret_cast<const float4*>(src);
    const auto* lo = reinterpret_cast<const float4*>(base + (self == 0 ? x.xcap : 0));
    const auto* hi = reinterpret_cast<const float4*>(base + (self == 2 ? x.xcap : 2*x.xcap));
    for (int t = 0; t < T; ++t) mine[t * (W / 4) + col] = local[t * (LD / 4) + col];
    __threadfence_system();
    __syncthreads();
    if (col == 0) flag[self] = epoch;
    if (col != self && col < (CPU ? 4 : 3)) {
        while (flag[col == 3 ? MAX_CARDS : col] != epoch) { }
        __threadfence_system();
    }
    __syncthreads();
#pragma unroll 2
    for (int t = 0; t < T; ++t) {
        const int i = t * (W / 4) + col;
        const float4 a = local[t * (LD / 4) + col], b = __ldcv(lo + i), c = __ldcv(hi + i);
        const float4 v0 = self == 0 ? a : b, v1 = self == 1 ? a : (self == 0 ? b : c), v2 = self == 2 ? a : c;
        float4 sum = make_float4(v0.x + v1.x + v2.x, v0.y + v1.y + v2.y, v0.z + v1.z + v2.z, v0.w + v1.w + v2.w);
        if (CPU && col >= N_EMBD / 4) {
            const float4 h = __ldcv(reinterpret_cast<const float4*>(base + (size_t) MAX_CARDS * x.xcap)
                                    + t * (LATENT / 4) + col - N_EMBD / 4);
            sum.x += h.x; sum.y += h.y; sum.z += h.z; sum.w += h.w;
        }
        reinterpret_cast<float4*>(dst)[t * (LD / 4) + col] = sum;
    }
}

// publish the routing of a MoE layer for the CPU experts: ids, weights, latent inputs, then the flag
__global__ void k_publish_route(const int* __restrict__ ids, const float* __restrict__ wts, const float* __restrict__ latent,
                                int T, int* __restrict__ h_ids, float* __restrict__ h_wts, float* __restrict__ h_lat,
                                volatile uint32_t* h_flag, uint32_t epoch) {
    for (int i = threadIdx.x; i < T * N_USED; i += blockDim.x) { h_ids[i] = ids[i]; h_wts[i] = wts[i]; }
    for (int i = threadIdx.x; i < T * LATENT; i += blockDim.x) h_lat[i] = latent[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *h_flag = epoch;
}


// ------------------------------------------------------------------------------------------------------------ MTP / misc
// rows of BF16 token embeddings (host-mapped table) for device-held ids -> float rows (ld).  A negative id is a
// picture row: row -1 - id of the host-mapped FP32 picture arena vis (the vision tower's output).
__global__ void k_embed_rows(const uint16_t* __restrict__ tab, const int* __restrict__ ids, float* __restrict__ out, int ld,
                             const float* __restrict__ vis = nullptr) {
    const int t = blockIdx.x, id = ids[t];
    if (id < 0) {
        const float* v = vis + (size_t) (-1 - id) * N_EMBD;
        for (int i = threadIdx.x; i < N_EMBD; i += blockDim.x) out[(size_t) t * ld + i] = v[i];
        return;
    }
    const uint16_t* r = tab + (size_t) id * N_EMBD;
    for (int i = threadIdx.x; i < N_EMBD; i += blockDim.x) out[(size_t) t * ld + i] = bf2f(r[i]);
}
// out = rms(x) * w with both row strides (optional Q8_0 output when blockDim==256 and N%32==0)
__global__ void k_rms_rows2(const float* __restrict__ x, int ldx, const float* __restrict__ w, float* __restrict__ out, int ldo,
                            int N, float eps, int8_t* __restrict__ xq = nullptr, float* __restrict__ xd = nullptr) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float* xr = x + (size_t) t * ldx;
    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, red);
    const float sc = rsqrtf(ss / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float o = xr[i] * sc * w[i];
        out[(size_t) t * ldo + i] = o;
        if (xq) {
            float d;
            xq[(size_t) t * ldo + i] = q8_lane(o, d);
            if ((threadIdx.x & 31) == 0) xd[(size_t) t * (ldo >> 5) + (i >> 5)] = d;
        }
    }
}
// draft pick over V logits (one block of 1024): greedy argmax when temp <= 0, else argmax over the min_p survivors of
// l / temp + gumbel(seed, pos, id) -- the same coupled noise the target sampler uses at that position.  ids map the
// rows to token ids (nullptr = identity).  Writes the token to out[0].  Scores with no finite value (NaN rows) leave no
// candidate: the pick is then the first pass's argmax if it found one, else row 0, and bad[0] (if given) is set to 1, so
// a draft is always a real token id (the target verifies drafts, so a fallback only costs speed).  prob[0] (if given): the
// probability of the pick among the candidates (0 for a fallback).
__global__ void k_draft_pick(const float* __restrict__ l, int V, const int* __restrict__ map, float temp, float min_p,
                             unsigned long long seed, int pos, int* __restrict__ out, int* __restrict__ out2,
                             int* __restrict__ bad = nullptr, float* __restrict__ prob = nullptr) {
    __shared__ float bv[32]; __shared__ int bi[32];
    __shared__ float lmax_s, zsum_s; __shared__ int amax_s;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float m = -INFINITY; int mi = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) if (l[i] > m) { m = l[i]; mi = i; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o); const int i2 = __shfl_xor_sync(0xffffffffu, mi, o);
        if (m2 > m || (m2 == m && i2 < mi)) { m = m2; mi = i2; }
    }
    if (lane == 0) { bv[w] = m; bi[w] = mi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = bv[0]; int bidx = bi[0];
        for (int k = 1; k < 32; ++k) if (bv[k] > b || (bv[k] == b && bi[k] < bidx)) { b = bv[k]; bidx = bi[k]; }
        lmax_s = b;
        amax_s = bidx >= 0 && bidx < V ? bidx : -1;
        if (temp <= 0.f) {
            const int t = amax_s >= 0 ? amax_s : 0;
            out[0] = map ? map[t] : t;
            if (out2) out2[0] = out[0];
            if (bad) bad[0] = amax_s < 0;
        }
    }
    __syncthreads();
    if (temp <= 0.f && !prob) return;
    const float inv = temp > 0.f ? 1.f / temp : 1.f, lm = lmax_s * inv;
    if (prob) {   // the candidates' sum, relative to the best one
        const float lo = temp > 0.f && min_p > 0.f ? lm + logf(min_p) : -INFINITY;
        float z = 0.f;
        for (int i = threadIdx.x; i < V; i += blockDim.x) { const float v = l[i] * inv; if (v >= lo) z += expf(v - lm); }
#pragma unroll
        for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        if (lane == 0) bv[w] = z;
        __syncthreads();
        if (threadIdx.x == 0) { float t = 0.f; for (int k = 0; k < 32; ++k) t += bv[k]; zsum_s = t; if (temp <= 0.f) prob[0] = amax_s >= 0 && t > 0.f ? 1.f / t : 0.f; }
        __syncthreads();
        if (temp <= 0.f) return;
    }
    const float fl = min_p > 0.f ? lm + logf(min_p) : -INFINITY;
    m = -INFINITY; mi = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = l[i] * inv;
        if (v < fl) continue;
        const int id = map ? map[i] : i;
        const float g = v + gumbel_noise(seed, pos, id);
        if (g > m || (g == m && id < mi)) { m = g; mi = id; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o); const int i2 = __shfl_xor_sync(0xffffffffu, mi, o);
        if (m2 > m || (m2 == m && i2 < mi)) { m = m2; mi = i2; }
    }
    __syncthreads();
    if (lane == 0) { bv[w] = m; bi[w] = mi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = bv[0]; int bidx = bi[0];
        for (int k = 1; k < 32; ++k) if (bv[k] > b || (bv[k] == b && bi[k] < bidx)) { b = bv[k]; bidx = bi[k]; }
        const bool none = bidx == 0x7fffffff;   // no finite candidate
        if (none) { const int t = amax_s >= 0 ? amax_s : 0; bidx = map ? map[t] : t; }
        if (prob) prob[0] = none || map ? 0.f : expf(l[bidx] * inv - lm) / zsum_s;
        out[0] = bidx;
        if (out2) out2[0] = bidx;
        if (bad) bad[0] = none;
    }
}

struct RowSmp {
    float temp;
    float log_min_p;   // <= -1e20f when min_p <= 0
    unsigned long long seed;
    int pos;
    int greedy;        // 1: force greedy argmax even if temp > 0
};
struct RowSmpArr { RowSmp r[MAXT]; };
constexpr int GSMP_G = 32;

// Mapped host exchange for multi-card distributed GPU coupled Gumbel sampling (zero logit D2H).
struct GsmpHost {
    float cmax[MAX_CARDS][MAXT];
    int   cidx[MAX_CARDS][MAXT];
    float gmax[MAX_CARDS][MAXT];
    int   gidx[MAX_CARDS][MAXT];
    volatile uint32_t flag1[MAX_CARDS];
};

// Parallel 32-CTA reduction: pass 1 finds local (max, argmax) over [id0, id0 + V).
__global__ void __launch_bounds__(256) k_gsmp_p1(const float* __restrict__ logits, int ldl, int V, int id0,
                                                 float* __restrict__ bmax, int* __restrict__ bidx) {
    __shared__ float bv[8]; __shared__ int bi[8];
    const int b = blockIdx.x, t = blockIdx.y;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int chunk = (V + GSMP_G - 1) / GSMP_G;
    const int i0 = b * chunk, i1 = min(V, i0 + chunk);
    const float* l = logits + (size_t) t * ldl;
    float m = -INFINITY; int mi = 0x7fffffff;
    for (int i = i0 + threadIdx.x; i < i1; i += 256) {
        const float v = l[i];
        const int id = id0 + i;
        if (v > m || (v == m && id < mi)) { m = v; mi = id; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, mi, o);
        if (m2 > m || (m2 == m && i2 < mi)) { m = m2; mi = i2; }
    }
    if (lane == 0) { bv[w] = m; bi[w] = mi; }
    __syncthreads();
    if (w == 0) {
        float bm = lane < 8 ? bv[lane] : -INFINITY;
        int bmi = lane < 8 ? bi[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, bm, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, bmi, o);
            if (m2 > bm || (m2 == bm && i2 < bmi)) { bm = m2; bmi = i2; }
        }
        if (lane == 0) { bmax[t * GSMP_G + b] = bm; bidx[t * GSMP_G + b] = bmi; }
    }
}

// Single-card 32-CTA pass 2 for fast draft pick (exact min_p-survivor prob for DraftPlan).
__global__ void __launch_bounds__(256) k_gsmp_p2_draft(const float* __restrict__ logits, int ldl, int V,
                                                       RowSmpArr rsa,
                                                       const float* __restrict__ bmax, const int* __restrict__ bidx,
                                                       float* __restrict__ gmax, int* __restrict__ gidx,
                                                       float* __restrict__ esum, int want_prob) {
    __shared__ float bv[8]; __shared__ int bi[8]; __shared__ float esv[8];
    __shared__ float lmax_s; __shared__ int amax_s;
    const int b = blockIdx.x, t = blockIdx.y;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (w == 0) {
        float bm = bmax[t * GSMP_G + lane];
        int bmi = bidx[t * GSMP_G + lane];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, bm, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, bmi, o);
            if (m2 > bm || (m2 == bm && i2 < bmi)) { bm = m2; bmi = i2; }
        }
        if (lane == 0) { lmax_s = bm; amax_s = bmi; }
    }
    __syncthreads();
    const RowSmp p = rsa.r[t];
    const float lm = lmax_s;
    if (!isfinite(lm) || amax_s < 0 || amax_s >= V) {
        if (threadIdx.x == 0) {
            gmax[t * GSMP_G + b] = -INFINITY;
            gidx[t * GSMP_G + b] = 0x7fffffff;
            if (esum) esum[t * GSMP_G + b] = 0.f;
        }
        return;
    }
    const bool do_gumbel = (!p.greedy && p.temp > 0.f);
    if (!do_gumbel && !want_prob) return;
    const float inv = p.temp > 0.f ? (1.f / p.temp) : 1.f;
    const float lm_inv = lm * inv;
    const float fl = (p.temp > 0.f && p.log_min_p > -1e20f) ? (lm_inv + p.log_min_p) : -INFINITY;
    const int chunk = (V + GSMP_G - 1) / GSMP_G;
    const int i0 = b * chunk, i1 = min(V, i0 + chunk);
    const float* l = logits + (size_t) t * ldl;
    float m = -INFINITY; int mi = 0x7fffffff; float se = 0.f;
    for (int i = i0 + threadIdx.x; i < i1; i += 256) {
        const float v = l[i] * inv;
        if (v < fl) continue;
        if (want_prob) se += __expf(v - lm_inv);
        if (do_gumbel) {
            const float g = v + gumbel_noise(p.seed, p.pos, i);
            if (g > m || (g == m && i < mi)) { m = g; mi = i; }
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        if (do_gumbel) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, mi, o);
            if (m2 > m || (m2 == m && i2 < mi)) { m = m2; mi = i2; }
        }
        if (want_prob) se += __shfl_xor_sync(0xffffffffu, se, o);
    }
    if (lane == 0) { bv[w] = m; bi[w] = mi; esv[w] = se; }
    __syncthreads();
    if (w == 0) {
        float bm = lane < 8 ? bv[lane] : -INFINITY;
        int bmi = lane < 8 ? bi[lane] : 0x7fffffff;
        float bse = lane < 8 ? esv[lane] : 0.f;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            if (do_gumbel) {
                const float m2 = __shfl_xor_sync(0xffffffffu, bm, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, bmi, o);
                if (m2 > bm || (m2 == bm && i2 < bmi)) { bm = m2; bmi = i2; }
            }
            if (want_prob) bse += __shfl_xor_sync(0xffffffffu, bse, o);
        }
        if (lane == 0) {
            gmax[t * GSMP_G + b] = bm;
            gidx[t * GSMP_G + b] = bmi;
            if (esum) esum[t * GSMP_G + b] = bse;
        }
    }
}

__global__ void __launch_bounds__(32) k_gsmp_fin_draft(const float* __restrict__ logits, int ldl, int V,
                                                       RowSmpArr rsa,
                                                       const float* __restrict__ bmax, const int* __restrict__ bidx,
                                                       const float* __restrict__ gmax, const int* __restrict__ gidx,
                                                       const float* __restrict__ esum,
                                                       const int* __restrict__ dst_idx, int step_j,
                                                       int* __restrict__ dtok, int* __restrict__ tok_out,
                                                       int* __restrict__ bad_out, float* __restrict__ prob_out) {
    const int a = blockIdx.x, lane = threadIdx.x;
    float bm = bmax[a * GSMP_G + lane];
    int bmi = bidx[a * GSMP_G + lane];
    float gm = gmax[a * GSMP_G + lane];
    int gmi = gidx[a * GSMP_G + lane];
    float se = esum ? esum[a * GSMP_G + lane] : 0.f;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, bm, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, bmi, o);
        if (m2 > bm || (m2 == bm && i2 < bmi)) { bm = m2; bmi = i2; }
        const float g2 = __shfl_xor_sync(0xffffffffu, gm, o);
        const int gi2 = __shfl_xor_sync(0xffffffffu, gmi, o);
        if (g2 > gm || (g2 == gm && gi2 < gmi)) { gm = g2; gmi = gi2; }
        if (esum) se += __shfl_xor_sync(0xffffffffu, se, o);
    }
    if (lane == 0) {
        const RowSmp p = rsa.r[a];
        const bool ok_m = isfinite(bm) && bmi >= 0 && bmi < V;
        const bool do_gumbel = (!p.greedy && p.temp > 0.f);
        int pk = 0, is_bad = 0;
        if (!ok_m) { pk = 0; is_bad = 1; }
        else if (!do_gumbel) { pk = bmi; is_bad = 0; }
        else if (gmi == 0x7fffffff) { pk = bmi; is_bad = 1; }
        else { pk = gmi; is_bad = 0; }
        const int slot_i = dst_idx ? dst_idx[a] : a;
        if (dst_idx) dtok[(size_t) slot_i * MAXT + step_j] = pk;
        else         dtok[step_j] = pk;
        if (tok_out) tok_out[a] = pk;
        if (bad_out) {
            if (dst_idx) bad_out[(size_t) slot_i * MAXT + step_j] = is_bad;
            else         bad_out[step_j] = is_bad;
        }
        if (prob_out) {
            float pr = 0.f;
            if (!is_bad && ok_m && se > 0.f) {
                const float inv = p.temp > 0.f ? (1.f / p.temp) : 1.f;
                pr = __expf((logits[(size_t) a * ldl + pk] - bm) * inv) / se;
            }
            prob_out[a] = pr;
        }
    }
}

// Multi-card target GPU sampling: 1 block per card reduces its 32 CTAs, exchanges (cmax, cidx) via GsmpHost,
// and computes global (glmax, gamax) per row t in 0..T-1.
__global__ void __launch_bounds__(256) k_gsmp_card_p1(const float* __restrict__ bmax, const int* __restrict__ bidx,
                                                      int T, int G, int self, uint32_t ep,
                                                      GsmpHost* __restrict__ h,
                                                      float* __restrict__ glmax, int* __restrict__ gamax) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (w < T) {
        float bm = bmax[w * GSMP_G + lane];
        int bmi = bidx[w * GSMP_G + lane];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, bm, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, bmi, o);
            if (m2 > bm || (m2 == bm && i2 < bmi)) { bm = m2; bmi = i2; }
        }
        if (lane == 0) { h->cmax[self][w] = bm; h->cidx[self][w] = bmi; }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) h->flag1[self] = ep;
    if (G > 1 && threadIdx.x < G && threadIdx.x != self) {
        while (h->flag1[threadIdx.x] != ep) { }
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x < T) {
        const int t = threadIdx.x;
        float bm = -INFINITY; int bmi = 0x7fffffff;
        for (int g = 0; g < G; ++g) {
            const float m2 = h->cmax[g][t];
            const int i2 = h->cidx[g][t];
            if (m2 > bm || (m2 == bm && i2 < bmi)) { bm = m2; bmi = i2; }
        }
        glmax[t] = bm;
        gamax[t] = bmi;
    }
}

// Multi-card pass 2: each card runs Gumbel-max on its [id0, id0 + V) slice using global glmax[t].
__global__ void __launch_bounds__(256) k_gsmp_p2_multi(const float* __restrict__ logits, int ldl, int V, int id0,
                                                       RowSmpArr rsa,
                                                       const float* __restrict__ glmax, const int* __restrict__ gamax,
                                                       float* __restrict__ gmax, int* __restrict__ gidx) {
    __shared__ float bv[8]; __shared__ int bi[8];
    const int b = blockIdx.x, t = blockIdx.y;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const RowSmp p = rsa.r[t];
    const float lm = glmax[t];
    if (!isfinite(lm) || gamax[t] < 0 || gamax[t] >= N_VOCAB || p.greedy || p.temp <= 0.f) {
        if (threadIdx.x == 0) { gmax[t * GSMP_G + b] = -INFINITY; gidx[t * GSMP_G + b] = 0x7fffffff; }
        return;
    }
    const float inv = 1.f / p.temp;
    const float lm_inv = lm * inv;
    const float fl = (p.log_min_p > -1e20f) ? (lm_inv + p.log_min_p) : -INFINITY;
    const int chunk = (V + GSMP_G - 1) / GSMP_G;
    const int i0 = b * chunk, i1 = min(V, i0 + chunk);
    const float* l = logits + (size_t) t * ldl;
    float m = -INFINITY; int mi = 0x7fffffff;
    for (int i = i0 + threadIdx.x; i < i1; i += 256) {
        const float v = l[i] * inv;
        if (v < fl) continue;
        const int id = id0 + i;
        const float g = v + gumbel_noise(p.seed, p.pos, id);
        if (g > m || (g == m && id < mi)) { m = g; mi = id; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, mi, o);
        if (m2 > m || (m2 == m && i2 < mi)) { m = m2; mi = i2; }
    }
    if (lane == 0) { bv[w] = m; bi[w] = mi; }
    __syncthreads();
    if (w == 0) {
        float bm = lane < 8 ? bv[lane] : -INFINITY;
        int bmi = lane < 8 ? bi[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, bm, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, bmi, o);
            if (m2 > bm || (m2 == bm && i2 < bmi)) { bm = m2; bmi = i2; }
        }
        if (lane == 0) { gmax[t * GSMP_G + b] = bm; gidx[t * GSMP_G + b] = bmi; }
    }
}

__global__ void __launch_bounds__(256) k_gsmp_card_p2(const float* __restrict__ gmax, const int* __restrict__ gidx,
                                                      int T, int self, GsmpHost* __restrict__ h) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (w < T) {
        float gm = gmax[w * GSMP_G + lane];
        int gmi = gidx[w * GSMP_G + lane];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, gm, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, gmi, o);
            if (m2 > gm || (m2 == gm && i2 < gmi)) { gm = m2; gmi = i2; }
        }
        if (lane == 0) { h->gmax[self][w] = gm; h->gidx[self][w] = gmi; }
    }
}

__global__ void k_kv_pages(uint8_t* __restrict__ arr, uint8_t* __restrict__ blob, size_t rb, const int* __restrict__ pages, int to_blob) {
    const size_t n = (size_t) KV_PAGE * rb / 8;
    uint2* a = reinterpret_cast<uint2*>(arr + (size_t) pages[blockIdx.x] * KV_PAGE * rb);
    uint2* b = reinterpret_cast<uint2*>(blob + (size_t) blockIdx.x * KV_PAGE * rb);
    if (to_blob) for (size_t j = threadIdx.x; j < n; j += blockDim.x) b[j] = a[j];
    else         for (size_t j = threadIdx.x; j < n; j += blockDim.x) a[j] = b[j];
}

}  // namespace nc
