// engine/nc_prefill.cuh - batched prompt kernels of tridem-engine: T rows (hundreds to thousands) per call.
// Dense matrices go through cuBLAS (Q8_0 dequantized to fp16, fp32 accumulate); these are the rest: hyper-connection
// reads with fp16 copies, the gated delta product split into a parallel pre-pass, a column-parallel scan and a
// post-pass, and a grouped MXFP4 expert GEMM on bf16 tensor cores.
#pragma once

#include <cuda_bf16.h>

#include "nc_kernels.cuh"

namespace nc {

// out = hc_read rows (same math as k_hc_read) into fp32 and/or fp16 [T][N]; single-pass float4 register-cached!
__global__ void k_hc_read_pf(const float* __restrict__ S, const float* __restrict__ w3, const float* __restrict__ norm,
                             float* __restrict__ o32, __half* __restrict__ o16, int N, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float* s0 = S + (size_t) t * 3 * N;
    const float w0 = w3[0], w1 = w3[1], w2 = w3[2];
    if (N == 3072 && blockDim.x == 256) {
        const float4* a0 = reinterpret_cast<const float4*>(s0);
        const float4* a1 = reinterpret_cast<const float4*>(s0 + N);
        const float4* a2 = reinterpret_cast<const float4*>(s0 + 2 * N);
        const float4* np = reinterpret_cast<const float4*>(norm);
        float4 vv[3]; float ss = 0.f;
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int i = threadIdx.x + 256 * u;
            const float4 x = a0[i], y = a1[i], z = a2[i];
            const float4 v = make_float4(w0*x.x+w1*y.x+w2*z.x, w0*x.y+w1*y.y+w2*z.y,
                                         w0*x.z+w1*y.z+w2*z.z, w0*x.w+w1*y.w+w2*z.w);
            vv[u] = v;
            ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
        ss = block_sum(ss, red);
        const float sc = rsqrtf(ss / (float) N + eps);
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int i = threadIdx.x + 256 * u;
            const float4 n = np[i];
            const float4 o = make_float4(vv[u].x*sc*n.x, vv[u].y*sc*n.y, vv[u].z*sc*n.z, vv[u].w*sc*n.w);
            if (o32) reinterpret_cast<float4*>(o32 + (size_t) t * N)[i] = o;
            if (o16) reinterpret_cast<uint2*>(o16 + (size_t) t * N)[i] = make_uint2(pack_h2(o.x, o.y), pack_h2(o.z, o.w));
        }
        return;
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = w0 * s0[i] + w1 * s0[N + i] + w2 * s0[2 * N + i];
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float sc = rsqrtf(ss / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = w0 * s0[i] + w1 * s0[N + i] + w2 * s0[2 * N + i];
        const float o = v * sc * norm[i];
        if (o32) o32[(size_t) t * N + i] = o;
        if (o16) o16[(size_t) t * N + i] = __float2half(o);
    }
}

// Fused prefill double hc_read (reads S once for attn + moe; N == 3072, blockDim == 256)
__global__ void k_hc_read2_pf(const float* __restrict__ S,
                              const float* __restrict__ wa, const float* __restrict__ na, float* __restrict__ oa32, __half* __restrict__ oa16,
                              const float* __restrict__ wm, const float* __restrict__ nm, float* __restrict__ om32, __half* __restrict__ om16,
                              int N, float eps) {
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
    float4 va[3], vm[3]; float s1 = 0.f, s2 = 0.f;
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
    const float sc1 = rsqrtf(s1 / (float) N + eps), sc2 = rsqrtf(s2 / (float) N + eps);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int i = threadIdx.x + 256 * u;
        const float4 n1 = nap[i], n2 = nmp[i];
        const float4 o1 = make_float4(va[u].x*sc1*n1.x, va[u].y*sc1*n1.y, va[u].z*sc1*n1.z, va[u].w*sc1*n1.w);
        const float4 o2 = make_float4(vm[u].x*sc2*n2.x, vm[u].y*sc2*n2.y, vm[u].z*sc2*n2.z, vm[u].w*sc2*n2.w);
        if (oa32) reinterpret_cast<float4*>(oa32 + (size_t) t * N)[i] = o1;
        if (oa16) reinterpret_cast<uint2*>(oa16 + (size_t) t * N)[i] = make_uint2(pack_h2(o1.x, o1.y), pack_h2(o1.z, o1.w));
        if (om32) reinterpret_cast<float4*>(om32 + (size_t) t * N)[i] = o2;
        if (om16) reinterpret_cast<uint2*>(om16 + (size_t) t * N)[i] = make_uint2(pack_h2(o2.x, o2.y), pack_h2(o2.z, o2.w));
    }
}

// Fused prefill hc_write + hc_read (N == 3072, blockDim == 256)
template <typename U = float>
__global__ void k_hc_write_read_pf(float* __restrict__ S, const float* __restrict__ mix, const float* __restrict__ ww,
                                   const U* __restrict__ u, int ldu,
                                   const float* __restrict__ wr, const float* __restrict__ norm,
                                   float* __restrict__ o32, __half* __restrict__ o16, int N, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    float* s = S + (size_t) t * 3 * N;
    float4* s0p = reinterpret_cast<float4*>(s);
    float4* s1p = reinterpret_cast<float4*>(s + N);
    float4* s2p = reinterpret_cast<float4*>(s + 2 * N);
    const U* ur = u + (size_t) t * ldu;
    const float4* np = reinterpret_cast<const float4*>(norm);
    const float m0=mix[0], m1=mix[1], m2=mix[2], m3=mix[3], m4=mix[4], m5=mix[5], m6=mix[6], m7=mix[7], m8=mix[8];
    const float k0=ww[0], k1=ww[1], k2=ww[2], w0=wr[0], w1=wr[1], w2=wr[2];
    float4 vv[3]; float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 256 * j;
        const float4 a = s0p[i], b = s1p[i], c = s2p[i], x = load_u4(ur, i);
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
        if (o32) reinterpret_cast<float4*>(o32 + (size_t) t * N)[i] = o;
        if (o16) reinterpret_cast<uint2*>(o16 + (size_t) t * N)[i] = make_uint2(pack_h2(o.x, o.y), pack_h2(o.z, o.w));
    }
}

// Fused prefill hc_write + double hc_read (N == 3072, blockDim == 256)
template <typename U = float>
__global__ void k_hc_write_read2_pf(float* __restrict__ S, const float* __restrict__ mix, const float* __restrict__ ww,
                                    const U* __restrict__ u, int ldu,
                                    const float* __restrict__ wm, const float* __restrict__ nm, float* __restrict__ om32, __half* __restrict__ om16,
                                    const float* __restrict__ wa, const float* __restrict__ na, float* __restrict__ oa32, __half* __restrict__ oa16,
                                    int N, float eps) {
    __shared__ float red1[32], red2[32];
    const int t = blockIdx.x;
    float* s = S + (size_t) t * 3 * N;
    float4* s0p = reinterpret_cast<float4*>(s);
    float4* s1p = reinterpret_cast<float4*>(s + N);
    float4* s2p = reinterpret_cast<float4*>(s + 2 * N);
    const U* ur = u + (size_t) t * ldu;
    const float4* nmp = reinterpret_cast<const float4*>(nm);
    const float4* nap = reinterpret_cast<const float4*>(na);
    const float m0=mix[0], m1=mix[1], m2=mix[2], m3=mix[3], m4=mix[4], m5=mix[5], m6=mix[6], m7=mix[7], m8=mix[8];
    const float k0=ww[0], k1=ww[1], k2=ww[2], q0=wm[0], q1=wm[1], q2=wm[2], a0=wa[0], a1=wa[1], a2=wa[2];
    float4 vm[3], va[3]; float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 256 * j;
        const float4 a = s0p[i], b = s1p[i], c = s2p[i], x = load_u4(ur, i);
        const float4 r0 = make_float4(m0*a.x+m1*b.x+m2*c.x+k0*x.x, m0*a.y+m1*b.y+m2*c.y+k0*x.y, m0*a.z+m1*b.z+m2*c.z+k0*x.z, m0*a.w+m1*b.w+m2*c.w+k0*x.w);
        const float4 r1 = make_float4(m3*a.x+m4*b.x+m5*c.x+k1*x.x, m3*a.y+m4*b.y+m5*c.y+k1*x.y, m3*a.z+m4*b.z+m5*c.z+k1*x.z, m3*a.w+m4*b.w+m5*c.w+k1*x.w);
        const float4 r2 = make_float4(m6*a.x+m7*b.x+m8*c.x+k2*x.x, m6*a.y+m7*b.y+m8*c.y+k2*x.y, m6*a.z+m7*b.z+m8*c.z+k2*x.z, m6*a.w+m7*b.w+m8*c.w+k2*x.w);
        s0p[i] = r0; s1p[i] = r1; s2p[i] = r2;
        vm[j] = make_float4(q0*r0.x+q1*r1.x+q2*r2.x, q0*r0.y+q1*r1.y+q2*r2.y, q0*r0.z+q1*r1.z+q2*r2.z, q0*r0.w+q1*r1.w+q2*r2.w);
        va[j] = make_float4(a0*r0.x+a1*r1.x+a2*r2.x, a0*r0.y+a1*r1.y+a2*r2.y, a0*r0.z+a1*r1.z+a2*r2.z, a0*r0.w+a1*r1.w+a2*r2.w);
        s1 += vm[j].x*vm[j].x + vm[j].y*vm[j].y + vm[j].z*vm[j].z + vm[j].w*vm[j].w;
        s2 += va[j].x*va[j].x + va[j].y*va[j].y + va[j].z*va[j].z + va[j].w*va[j].w;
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
        const float4 n1 = nmp[i], n2 = nap[i];
        const float4 o1 = make_float4(vm[j].x*sc1*n1.x, vm[j].y*sc1*n1.y, vm[j].z*sc1*n1.z, vm[j].w*sc1*n1.w);
        const float4 o2 = make_float4(va[j].x*sc2*n2.x, va[j].y*sc2*n2.y, va[j].z*sc2*n2.z, va[j].w*sc2*n2.w);
        if (om32) reinterpret_cast<float4*>(om32 + (size_t) t * N)[i] = o1;
        if (om16) reinterpret_cast<uint2*>(om16 + (size_t) t * N)[i] = make_uint2(pack_h2(o1.x, o1.y), pack_h2(o1.z, o1.w));
        if (oa32) reinterpret_cast<float4*>(oa32 + (size_t) t * N)[i] = o2;
        if (oa16) reinterpret_cast<uint2*>(oa16 + (size_t) t * N)[i] = make_uint2(pack_h2(o2.x, o2.y), pack_h2(o2.z, o2.w));
    }
}

// Fast float -> int8 Q8_0 quantize (1 warp per 32-element block)
__global__ void k_pf_quant_lat_i8(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ d, int T) {
    constexpr int NB = LATENT / 32;
    const int bi = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (bi >= T * NB) return;
    const int lane = threadIdx.x & 31;
    const float v = x[(size_t) bi * 32 + lane];
    const float m = warp_max(fabsf(v));
    q[(size_t) bi * 32 + lane] = m > 0.f ? (int8_t) __float2int_rn(v * (127.f / m)) : (int8_t) 0;
    if (!lane) d[bi] = m * (1.f / 127.f);
}

// fp32 rows -> fp16 rows
__global__ void k_f2h(const float* __restrict__ x, int ldx, __half* __restrict__ y, int ldy, int N, int T) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) N * T) return;
    const int t = (int) (idx / N), i = (int) (idx - (size_t) t * N);
    y[(size_t) t * ldy + i] = __float2half(x[(size_t) t * ldx + i]);
}
// vectorized fp32 [T][W] (stride ldx) -> packed fp16 [T][W] (W, ldx % 8 == 0)
__global__ void k_f2h_pack8(const float* __restrict__ x, int ldx, __half* __restrict__ y, int W, int T) {
    const int W8 = W >> 3;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) W8 * T) return;
    const int t = (int) (idx / W8), c = (int) (idx - (size_t) t * W8) * 8;
    const float4 a = *reinterpret_cast<const float4*>(x + (size_t) t * ldx + c);
    const float4 b = *reinterpret_cast<const float4*>(x + (size_t) t * ldx + c + 4);
    reinterpret_cast<uint4*>(y)[idx] = make_uint4(pack_h2(a.x, a.y), pack_h2(a.z, a.w), pack_h2(b.x, b.y), pack_h2(b.z, b.w));
}
// y = fp16(relu2c(x))
__global__ void k_relu2c_h(const float* __restrict__ x, int ldx, __half* __restrict__ y, int ldy, int N, int T) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) N * T) return;
    const int t = (int) (idx / N), i = (int) (idx - (size_t) t * N);
    y[(size_t) t * ldy + i] = __float2half(relu2c(x[(size_t) t * ldx + i]));
}
// in-place fp16 relu2c (4x half2 per thread, total elements % 8 == 0)
__global__ void k_relu2c_h16(__half* __restrict__ x, size_t n8) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 v = reinterpret_cast<uint4*>(x)[i];
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]), f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
    v.x = pack_h2(relu2c(f0.x), relu2c(f0.y));
    v.y = pack_h2(relu2c(f1.x), relu2c(f1.y));
    v.z = pack_h2(relu2c(f2.x), relu2c(f2.y));
    v.w = pack_h2(relu2c(f3.x), relu2c(f3.y));
    reinterpret_cast<uint4*>(x)[i] = v;
}
// Q8_0 (int8 rows + one fp16 scale per 32) -> fp16, 8 values per thread
__global__ void k_q8_deq(const int8_t* __restrict__ q, const __half* __restrict__ d, __half* __restrict__ o, size_t n8) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const int2 v = reinterpret_cast<const int2*>(q)[i];
    const float s = __half2float(d[i >> 2]);
    const int w[2] = {v.x, v.y};
    uint32_t r[4];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const __half2 a = __floats2half2_rn((float) (int8_t) w[k] * s, (float) (int8_t) (w[k] >> 8) * s);
        const __half2 b = __floats2half2_rn((float) (int8_t) (w[k] >> 16) * s, (float) (int8_t) (w[k] >> 24) * s);
        r[2 * k] = *reinterpret_cast<const uint32_t*>(&a);
        r[2 * k + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
    reinterpret_cast<uint4*>(o)[i] = make_uint4(r[0], r[1], r[2], r[3]);
}
// LayerNorm rows -> fp16 (k_ln_rows' math)
__global__ void k_ln_rows_h(const float* __restrict__ x, int ldx, const float* __restrict__ w, const float* __restrict__ b,
                            __half* __restrict__ out, int ldo, int N, float eps) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float s = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) s += xr[i];
    const float mu = block_sum(s, red) / N;
    float v = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) { const float d = xr[i] - mu; v += d * d; }
    const float sc = rsqrtf(block_sum(v, red) / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) out[(size_t) blockIdx.x * ldo + i] = __float2half((xr[i] - mu) * sc * w[i] + b[i]);
}
// RMS norm rows (strided in) -> fp16
template <typename U = float>
__global__ void k_rms_rows_h(const U* __restrict__ x, int ldx, const float* __restrict__ w, __half* __restrict__ out, int ldo, int N, float eps) {
    __shared__ float red[32];
    const U* xr = x + (size_t) blockIdx.x * ldx;
    if constexpr (sizeof(U) == 2) {
        float ss = 0.f;
        for (int i = threadIdx.x; i < N; i += blockDim.x) { const float v = __half2float(xr[i]); ss += v * v; }
        ss = block_sum(ss, red);
        const float sc = rsqrtf(ss / N + eps);
        for (int i = threadIdx.x; i < N; i += blockDim.x) out[(size_t) blockIdx.x * ldo + i] = __float2half(__half2float(xr[i]) * sc * w[i]);
    } else {
        float ss = 0.f;
        for (int i = threadIdx.x; i < N; i += blockDim.x) ss += xr[i] * xr[i];
        ss = block_sum(ss, red);
        const float sc = rsqrtf(ss / N + eps);
        for (int i = threadIdx.x; i < N; i += blockDim.x) out[(size_t) blockIdx.x * ldo + i] = __float2half(xr[i] * sc * w[i]);
    }
}

// ------------------------------------------------------------------------------------------------------------------ GDP
// Per (row, head) record: q 128 | k 3x128 | v 3x64 (conv + silu, q and k l2-normalized) | beta 3 | decay 1
constexpr int GDP_NCH = GDP_D + GDP_R * (GDP_D + GDP_V);   // 704
constexpr int GREC = GDP_NCH + GDP_R + 1;                  // 708
struct RecH { __half v[GDP_NCH]; float bg[GDP_R + 1]; };   // 1424 B (2x smaller than GREC floats!)
static_assert(sizeof(RecH) == 1424, "RecH size");
__device__ __forceinline__ int gdp_chan(int HL, int hl, int idx) {   // record index -> the card's channel (k_gdp's order)
    if (idx < GDP_D) return hl * GDP_D + idx;
    if (idx < GDP_D * (1 + GDP_R)) { const int s = (idx - GDP_D) / GDP_D, i = (idx - GDP_D) % GDP_D; return HL * GDP_D + s * HL * GDP_D + hl * GDP_D + i; }
    const int r = idx - GDP_D * (1 + GDP_R), s = r / GDP_V, i = r % GDP_V;
    return HL * GDP_D * (1 + GDP_R) + s * HL * GDP_V + hl * GDP_V + i;
}
// grid (T, HL), 256 threads.  hist [3][CHL]: the conv inputs of the 3 rows before row 0 (oldest first).
__global__ void __launch_bounds__(256) k_gdp_pre(const float* __restrict__ proj, int ldp, const float* __restrict__ conv_w,
                                                 const float* __restrict__ hist, const float* __restrict__ a, const float* __restrict__ dt_b,
                                                 int HL, float* __restrict__ rec) {
    const int t = blockIdx.x, hl = blockIdx.y, tid = threadIdx.x;
    const int CHL = HL * GDP_NCH;
    __shared__ float v[GDP_NCH];
    for (int idx = tid; idx < GDP_NCH; idx += blockDim.x) {
        const int c = gdp_chan(HL, hl, idx);
        float x[4];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int tt = t - 3 + d;
            x[d] = tt >= 0 ? proj[(size_t) tt * ldp + c] : hist[(size_t) (tt + 3) * CHL + c];
        }
        const float* w = conv_w + (size_t) c * 4;
        const float y = x[0] * w[0] + x[1] * w[1] + x[2] * w[2] + x[3] * w[3];
        v[idx] = siluf_(y);
    }
    __syncthreads();
    const int lane = tid & 31, w = tid >> 5;
    if (w < 1 + GDP_R) {   // l2 norms of q and the 3 k (eps 1e-6 on the sum of squares)
        float* vec = v + w * GDP_D;
        float x[4], ss = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) { x[u] = vec[lane + 32 * u]; ss += x[u] * x[u]; }
        ss = warp_sum(ss);
        const float sc = rsqrtf(ss + 1e-6f);
#pragma unroll
        for (int u = 0; u < 4; ++u) vec[lane + 32 * u] = x[u] * sc;
    }
    __syncthreads();
    float* r = rec + ((size_t) t * HL + hl) * GREC;
    for (int idx = tid; idx < GDP_NCH; idx += blockDim.x) r[idx] = v[idx];
    if (tid < GDP_R + 1) {
        const float* tail = proj + (size_t) t * ldp + HL * GDP_D * (1 + GDP_R) + HL * GDP_V * GDP_R + HL * GDP_V;   // beta, then alpha
        if (tid < GDP_R) r[GDP_NCH + tid] = sigmoidf_(tail[tid * HL + hl]);
        else r[GDP_NCH + GDP_R] = expf(softplusf_(tail[GDP_R * HL + hl] + dt_b[hl]) * a[hl]);
    }
}
// The recurrence: one warp per (head, v column), lane holds S[lane + 32u][j].  st_in / st_out [HL][128][64].
// O [T][HL*64] = (S^T q) / sqrt(128) after the 3 delta steps of each row.  grid HL*64/8 blocks of 256.
__global__ void __launch_bounds__(256) k_gdp_scan(const float* __restrict__ rec, int HL, int T, const float* __restrict__ st_in,
                                                  float* __restrict__ st_out, float* __restrict__ O) {
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int hl = gw >> 6, j = gw & 63;
    if (hl >= HL) return;
    const size_t base = (size_t) hl * GDP_D * GDP_V;
    float S[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) S[u] = st_in[base + (size_t) (lane + 32 * u) * GDP_V + j];
    const float scale = rsqrtf((float) GDP_D);
    // software pipeline: this row's inputs in registers, the next row's loads issued before the math
    float q[4], k[GDP_R][4], vj[GDP_R], be[GDP_R], g;
    auto load = [&](int t, float (&q_)[4], float (&k_)[GDP_R][4], float (&vj_)[GDP_R], float (&be_)[GDP_R], float& g_) {
        const float* r = rec + ((size_t) t * HL + hl) * GREC;
#pragma unroll
        for (int u = 0; u < 4; ++u) q_[u] = r[lane + 32 * u];
#pragma unroll
        for (int s = 0; s < GDP_R; ++s) {
#pragma unroll
            for (int u = 0; u < 4; ++u) k_[s][u] = r[GDP_D + s * GDP_D + lane + 32 * u];
            vj_[s] = r[GDP_D * (1 + GDP_R) + s * GDP_V + j];
            be_[s] = r[GDP_NCH + s];
        }
        g_ = r[GDP_NCH + GDP_R];
    };
    if (T > 0) load(0, q, k, vj, be, g);
    for (int t = 0; t < T; ++t) {
        float nq[4], nk[GDP_R][4], nvj[GDP_R], nbe[GDP_R], ng;
        if (t + 1 < T) load(t + 1, nq, nk, nvj, nbe, ng);
#pragma unroll
        for (int u = 0; u < 4; ++u) S[u] *= g;
#pragma unroll
        for (int s = 0; s < GDP_R; ++s) {
            float ks = S[0] * k[s][0] + S[1] * k[s][1] + S[2] * k[s][2] + S[3] * k[s][3];
            ks = warp_sum(ks);
            const float d = (vj[s] - ks) * be[s];
#pragma unroll
            for (int u = 0; u < 4; ++u) S[u] += k[s][u] * d;
        }
        float o = S[0] * q[0] + S[1] * q[1] + S[2] * q[2] + S[3] * q[3];
        o = warp_sum(o);
        if (lane == 0) O[(size_t) t * HL * GDP_V + hl * GDP_V + j] = o * scale;
        if (t + 1 < T) {
#pragma unroll
            for (int u = 0; u < 4; ++u) q[u] = nq[u];
#pragma unroll
            for (int s = 0; s < GDP_R; ++s) {
#pragma unroll
                for (int u = 0; u < 4; ++u) k[s][u] = nk[s][u];
                vj[s] = nvj[s]; be[s] = nbe[s];
            }
            g = ng;
        }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) st_out[base + (size_t) (lane + 32 * u) * GDP_V + j] = S[u];
}
// gate (silu), per-head RMS norm over 64, ssm_norm -> fp16 out [T][HL*64].  grid T, block HL*64.
__global__ void k_gdp_post(const float* __restrict__ O, const float* __restrict__ proj, int ldp, const float* __restrict__ norm,
                           int HL, __half* __restrict__ out, int ldo) {
    __shared__ float hs[16];   // a block is 8 heads of one row: all 24 on one card are more threads than a block may have
    const int t = blockIdx.x, tid = blockIdx.y * 512 + threadIdx.x, hl = tid >> 6, j = tid & 63, w = threadIdx.x >> 5;
    if (hl >= HL) return;
    const float* gate = proj + (size_t) t * ldp + HL * GDP_D * (1 + GDP_R) + HL * GDP_V * GDP_R;
    const float o = O[(size_t) t * HL * GDP_V + tid] * siluf_(gate[hl * GDP_V + j]);
    const float ss = warp_sum(o * o);
    if ((tid & 31) == 0) hs[w] = ss;
    __syncthreads();
    const float sh = hs[w & ~1] + hs[w | 1];
    out[(size_t) t * ldo + tid] = __float2half(o * rsqrtf(sh / GDP_V + RMS_EPS) * norm[tid]);
}
// the conv state after the last row: inputs of rows T-3..T-1 (older ones from hist_in) -> hist_new [3][CHL]
__global__ void k_gdp_conv_save(const float* __restrict__ proj, int ldp, const float* __restrict__ hist_in, float* __restrict__ hist_new,
                                int CHL, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CHL) return;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        const int tt = T - 3 + d;
        hist_new[(size_t) d * CHL + c] = tt >= 0 ? proj[(size_t) tt * ldp + c] : hist_in[(size_t) (tt + 3) * CHL + c];
    }
}

// ---------------------------------------------------------------------------------------------------------------- MoE
// picks (t*10 + k) of the experts this card computes (own[e] != -1), grouped by expert
// Y[t][i] += X[t][i], i < N (N, ldx, ldy % 4 == 0)
__global__ void k_pf_add_rows(const float* __restrict__ X, int ldx, float* __restrict__ Y, int ldy, int N, int T) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int N4 = N >> 2;
    if (i >= (size_t) N4 * T) return;
    const size_t t = i / N4, k = i - t * N4;
    const float4 a = __ldg(reinterpret_cast<const float4*>(X + t * ldx) + k);
    float4* y = reinterpret_cast<float4*>(Y + t * ldy) + k;
    float4 b = *y; b.x += a.x; b.y += a.y; b.z += a.z; b.w += a.w; *y = b;
}
__global__ void k_moe_count(const int* __restrict__ ids, int n, const int* __restrict__ own, int* __restrict__ cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    if (own[e] != -1) atomicAdd(&cnt[e], 1);
}
__global__ void k_moe_scatter(const int* __restrict__ ids, int n, const int* __restrict__ off, int* __restrict__ cur, int* __restrict__ plist) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    const int o = off[e];
    if (o >= 0) plist[o + atomicAdd(&cur[e], 1)] = i;
}
struct MoeTile {
    const uint8_t* w;   // the expert (repacked layout) in VRAM
    int p0;             // plist index of the tile's first row
    int rows;           // <= 128
    int h0;             // H row of the tile's first row
    int pad;
};
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void* p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// ---- dense Q8_0 matrices on the int8 tensor cores: Y[t][n] (+)= sum_k W[n][k] X[t][k].  Weights and activations have one scale per 128
// values (Card::up_mat / k_pf_quant_i8), so four products are summed as integers before anything is converted.  A tile is 128 rows x 128
// columns: 8 warps of 32 x 64, K in steps of 128, two of them in shared memory.  The scales lie by step: Xd[step][t], Wd[step][n].
__global__ void k_pf_quant_i8(const __half* __restrict__ x, int ldx, int8_t* __restrict__ q, float* __restrict__ d, int K, int T, int lt) {   // one warp per 128 values
    const int nb = K >> 7, bi = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (bi >= T * nb) return;
    const int t = bi / nb, b = bi - t * nb;
    const uint2 w = *reinterpret_cast<const uint2*>(x + (size_t) t * ldx + b * 128 + lane * 4);
    const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x)), v1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
    const float m = warp_max(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))));
    const float i = m > 0.f ? 127.f / m : 0.f;
    const uint32_t a = (uint32_t) __float2int_rn(v0.x * i) & 255u, e = (uint32_t) __float2int_rn(v0.y * i) & 255u, f = (uint32_t) __float2int_rn(v1.x * i) & 255u, h = (uint32_t) __float2int_rn(v1.y * i) & 255u;
    *reinterpret_cast<uint32_t*>(q + (size_t) t * K + b * 128 + lane * 4) = a | (e << 8) | (f << 16) | (h << 24);
    if (!lane) d[(size_t) b * lt + t] = m * (1.f / 127.f);
}
constexpr int QG_BM = 128, QG_BN = 128, QG_BK = 128, QG_ROW = 144;   // rows 144 bytes apart: an 8 x 16-byte ldmatrix touches every bank once
constexpr size_t QG_SMEM = 2 * (size_t) (QG_BM + QG_BN) * QG_ROW + 2 * (size_t) (QG_BM + QG_BN) * 4;
// The order of the tiles: neighbours in time share rows of both operands (GM x GN tiles at once), so most reads hit the L2 cache.
__device__ __forceinline__ void tile_at(int i, int MT, int NT, int GM, int GN, int& m, int& n) {
    const int ng = i / (MT * GN); i -= ng * MT * GN;
    const int gn = min(GN, NT - ng * GN), mg = i / (GM * gn); i -= mg * GM * gn;
    m = mg * GM + i / gn; n = ng * GN + i % gn;
}
template <class OUT, bool ACC>
__global__ void __launch_bounds__(256, 1) k_q8_gemm_i8(const int8_t* __restrict__ Wq, const __half* __restrict__ Wd, int ln, int N, int K,
                                                       const int8_t* __restrict__ Xq, const float* __restrict__ Xd, int lt, int T,
                                                       OUT* __restrict__ Y, int ldy) {
    extern __shared__ __align__(16) int8_t sm[];
    auto As = [&](int s, int r) { return sm + ((size_t) s * QG_BM + r) * QG_ROW; };
    auto Bs = [&](int s, int r) { return sm + ((size_t) (2 * QG_BM) + (size_t) s * QG_BN + r) * QG_ROW; };
    float* Ad = reinterpret_cast<float*>(sm + 2 * (size_t) (QG_BM + QG_BN) * QG_ROW);   // [2][BM]
    __half* Bd = reinterpret_cast<__half*>(Ad + 2 * QG_BM);                               // [2][BN]
    int mt_, nt_; tile_at(blockIdx.x, (T + QG_BM - 1) / QG_BM, (N + QG_BN - 1) / QG_BN, 4, 7, mt_, nt_);
    const int t0 = mt_ * QG_BM, n0 = nt_ * QG_BN, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, c = lane & 3;
    auto part = [&](int s, int st, int h) {
        const int k0 = st * QG_BK, i = tid + 256 * h, r = i >> 3, q = (i & 7) * 16;
        const int t = t0 + r, n = n0 + r;
        cp_async_16(As(s, r) + q, Xq + (size_t) (t < T ? t : 0) * K + k0 + q, t < T);
        cp_async_16(Bs(s, r) + q, Wq + (size_t) (n < N ? n : 0) * K + k0 + q, n < N);
    };
    auto scales = [&](int s, int st) {
        if (tid < QG_BM / 4) cp_async_16(Ad + s * QG_BM + tid * 4, Xd + (size_t) st * lt + t0 + tid * 4, true);
        else if (tid < QG_BM / 4 + QG_BN / 8) { const int e = (tid - QG_BM / 4) * 8; cp_async_16(Bd + s * QG_BN + e, Wd + (size_t) st * ln + n0 + e, true); }
    };
    auto fetch = [&](int s, int st) {
        scales(s, st);
#pragma unroll
        for (int h = 0; h < 4; ++h) part(s, st, h);
        cp_async_commit();
    };
    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[i][j][l] = 0.f;
    fetch(0, 0);
    cp_async_wait<0>();
    __syncthreads();
    const int nst = K / QG_BK;
    for (int st = 0; st < nst; ++st) {
        const int cur = st & 1;
        const bool more = st + 1 < nst;
        if (more) scales(cur ^ 1, st + 1);                 // the next step is fetched in five parts between the products
        int d[2][8][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int l = 0; l < 4; ++l) d[i][j][l] = 0;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a[2][4], b[8][2];
            if (more) part(cur ^ 1, st + 1, kb);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) ldsm_x4(a[mt], As(cur, wm * 32 + mt * 16 + (lane & 15)) + kb * 32 + (lane >> 4) * 16);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t r[4];
                ldsm_x4(r, Bs(cur, wn * 64 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) + kb * 32 + ((lane >> 3) & 1) * 16);
                b[2 * np][0] = r[0]; b[2 * np][1] = r[1]; b[2 * np + 1][0] = r[2]; b[2 * np + 1][1] = r[3];
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) mma_s8_16832(d[mt][nt], a[mt], b[nt]);
        }
        const float* ad = Ad + cur * QG_BM + wm * 32 + g; const __half* bd = Bd + cur * QG_BN + wn * 64 + 2 * c;
        const float am[2][2] = {{ad[0], ad[8]}, {ad[16], ad[24]}};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float2 bv = __half22float2(*reinterpret_cast<const __half2*>(bd + nt * 8)); const float b0 = bv.x, b1 = bv.y;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                acc[mt][nt][0] += (float) d[mt][nt][0] * (am[mt][0] * b0);
                acc[mt][nt][1] += (float) d[mt][nt][1] * (am[mt][0] * b1);
                acc[mt][nt][2] += (float) d[mt][nt][2] * (am[mt][1] * b0);
                acc[mt][nt][3] += (float) d[mt][nt][3] * (am[mt][1] * b1);
            }
        }
        if (more) { cp_async_commit(); cp_async_wait<0>(); }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = t0 + wm * 32 + mt * 16 + h * 8 + g;
            if (t >= T) continue;
            OUT* o = Y + (size_t) t * ldy;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n = n0 + wn * 64 + nt * 8 + 2 * c;
                if (n >= N) continue;
                float v0 = acc[mt][nt][2 * h], v1 = acc[mt][nt][2 * h + 1];
                if constexpr (sizeof(OUT) == 2) {
                    __half2* y = reinterpret_cast<__half2*>(o + n);
                    if constexpr (ACC) { const float2 p = __half22float2(*y); v0 += p.x; v1 += p.y; }
                    *y = __floats2half2_rn(v0, v1);
                } else {
                    float2* y = reinterpret_cast<float2*>(o + n);
                    if constexpr (ACC) { const float2 p = *y; v0 += p.x; v1 += p.y; }
                    *y = make_float2(v0, v1);
                }
            }
        }
}

// 16x16x16 helper on sm_86: C[16][16] += A[16][16] * B[16][16]^T (A row-major lda, B row-major ldb).
// Output mapping: g = lane>>2, c4 = lane&3 -> acc[nt][0..1] = (g, 8*nt + 2*c4 + 0..1), acc[nt][2..3] = (g+8, ...).
__device__ __forceinline__ void mma_16x16_f16(float (&acc)[2][4], const __half* Ap, int lda, const __half* Bp, int ldb, int lane) {
    uint32_t a[4], rr[4];
    ldsm_x4(a, Ap + (lane & 15) * lda + (lane >> 4) * 8);
    ldsm_x4(rr, Bp + ((lane & 7) + ((lane >> 4) << 3)) * ldb + ((lane >> 3) & 1) * 8);
    const uint32_t b0[2] = {rr[0], rr[1]}, b1[2] = {rr[2], rr[3]};
    mma_f16(acc[0], a, b0);
    mma_f16(acc[1], a, b1);
}

// FP16-proj GDP pre/post/conv_save (BT=8 sliding-window in registers: cuts strided reads 4x!)
template <bool REC_H = false>
__global__ void __launch_bounds__(256) k_gdp_pre_h(const __half* __restrict__ proj, int ldp, const float* __restrict__ conv_w,
                                                   const float* __restrict__ hist, const float* __restrict__ a, const float* __restrict__ dt_b,
                                                   int HL, int T, void* __restrict__ rec) {
    const int t0 = blockIdx.x * 8, hl = blockIdx.y, tid = threadIdx.x;
    const int CHL = HL * GDP_NCH;
    const int lane = tid & 31, warp = tid >> 5;
    constexpr int CPT = (GDP_NCH + 255) / 256;
    __shared__ float v[GDP_NCH];
    int cc[CPT];
    float x0[CPT], x1[CPT], x2[CPT], w0[CPT], w1[CPT], w2[CPT], w3[CPT];
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
        const int idx = tid + 256 * u;
        if (idx < GDP_NCH) {
            const int c = gdp_chan(HL, hl, idx);
            cc[u] = c;
            const float* wp = conv_w + (size_t) c * 4;
            w0[u] = __ldg(wp); w1[u] = __ldg(wp + 1); w2[u] = __ldg(wp + 2); w3[u] = __ldg(wp + 3);
            const int tt0 = t0 - 3, tt1 = t0 - 2, tt2 = t0 - 1;
            x0[u] = tt0 >= 0 ? __half2float(__ldg(&proj[(size_t) tt0 * ldp + c])) : __ldg(&hist[(size_t) (tt0 + 3) * CHL + c]);
            x1[u] = tt1 >= 0 ? __half2float(__ldg(&proj[(size_t) tt1 * ldp + c])) : __ldg(&hist[(size_t) (tt1 + 3) * CHL + c]);
            x2[u] = tt2 >= 0 ? __half2float(__ldg(&proj[(size_t) tt2 * ldp + c])) : __ldg(&hist[(size_t) (tt2 + 3) * CHL + c]);
        } else cc[u] = -1;
    }
    const float ah = __ldg(&a[hl]), dtbh = __ldg(&dt_b[hl]);
    const int tlim = min(8, T - t0);
    for (int dt = 0; dt < tlim; ++dt) {
        const int t = t0 + dt;
#pragma unroll
        for (int u = 0; u < CPT; ++u) {
            const int c = cc[u];
            if (c >= 0) {
                const float x3 = __half2float(__ldg(&proj[(size_t) t * ldp + c]));
                v[tid + 256 * u] = siluf_(x0[u] * w0[u] + x1[u] * w1[u] + x2[u] * w2[u] + x3 * w3[u]);
                x0[u] = x1[u]; x1[u] = x2[u]; x2[u] = x3;
            }
        }
        __syncthreads();
        if (warp < 1 + GDP_R) {
            float* vec = v + warp * GDP_D;
            float xv[4], ss = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) { xv[u] = vec[lane + 32 * u]; ss += xv[u] * xv[u]; }
            const float sc = rsqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
            for (int u = 0; u < 4; ++u) vec[lane + 32 * u] = xv[u] * sc;
        }
        __syncthreads();
        if constexpr (REC_H) {
            RecH* r = static_cast<RecH*>(rec) + ((size_t) t * HL + hl);
#pragma unroll
            for (int u = 0; u < CPT; ++u) {
                const int idx = tid + 256 * u;
                if (idx < GDP_NCH) r->v[idx] = __float2half(v[idx]);
            }
            if (tid < GDP_R + 1) {
                const __half* tail = proj + (size_t) t * ldp + HL * GDP_D * (1 + GDP_R) + HL * GDP_V * GDP_R + HL * GDP_V;
                if (tid < GDP_R) r->bg[tid] = sigmoidf_(__half2float(__ldg(&tail[tid * HL + hl])));
                else r->bg[GDP_R] = expf(softplusf_(__half2float(__ldg(&tail[GDP_R * HL + hl])) + dtbh) * ah);
            }
        } else {
            float* r = static_cast<float*>(rec) + ((size_t) t * HL + hl) * GREC;
#pragma unroll
            for (int u = 0; u < CPT; ++u) {
                const int idx = tid + 256 * u;
                if (idx < GDP_NCH) r[idx] = v[idx];
            }
            if (tid < GDP_R + 1) {
                const __half* tail = proj + (size_t) t * ldp + HL * GDP_D * (1 + GDP_R) + HL * GDP_V * GDP_R + HL * GDP_V;
                if (tid < GDP_R) r[GDP_NCH + tid] = sigmoidf_(__half2float(__ldg(&tail[tid * HL + hl])));
                else r[GDP_NCH + GDP_R] = expf(softplusf_(__half2float(__ldg(&tail[GDP_R * HL + hl])) + dtbh) * ah);
            }
        }
        __syncthreads();
    }
}
__global__ void k_gdp_post_h(const float* __restrict__ O, const __half* __restrict__ proj, int ldp, const float* __restrict__ norm,
                             int HL, __half* __restrict__ out, int ldo) {
    __shared__ float hs[16];   // a block is 8 heads of one row (as k_gdp_post)
    const int t = blockIdx.x, tid = blockIdx.y * 512 + threadIdx.x, hl = tid >> 6, j = tid & 63, w = threadIdx.x >> 5;
    if (hl >= HL) return;
    const __half* gate = proj + (size_t) t * ldp + HL * GDP_D * (1 + GDP_R) + HL * GDP_V * GDP_R;
    const float o = O[(size_t) t * HL * GDP_V + tid] * siluf_(__half2float(gate[hl * GDP_V + j]));
    const float ss = warp_sum(o * o);
    if ((tid & 31) == 0) hs[w] = ss;
    __syncthreads();
    const float sh = hs[w & ~1] + hs[w | 1];
    out[(size_t) t * ldo + tid] = __float2half(o * rsqrtf(sh / GDP_V + RMS_EPS) * norm[tid]);
}
__global__ void k_gdp_conv_save_h(const __half* __restrict__ proj, int ldp, const float* __restrict__ hist_in, float* __restrict__ hist_new,
                                  int CHL, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CHL) return;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        const int tt = T - 3 + d;
        hist_new[(size_t) d * CHL + c] = tt >= 0 ? __half2float(proj[(size_t) tt * ldp + c]) : hist_in[(size_t) (tt + 3) * CHL + c];
    }
}

// All-Tensor-Core Chunkwise WY DeltaNet Scan for sm_86 (CH=16, M=48): replaces sequential k_gdp_scan!
constexpr int WY_CH = 16, WY_M = WY_CH * GDP_R;
struct WyChunk {
    __half W[WY_M * GDP_D];
    __half U[WY_M * GDP_V];
    __half Kd[GDP_D * WY_M];
    __half Qd[WY_CH * GDP_D];
    __half QK[WY_CH * WY_M];
    float gend;
    float pad[3];
};

template <bool REC_H = false>
__global__ void __launch_bounds__(256) k_wy_prep3(const void* __restrict__ rec, int HL, int T, int c0, WyChunk* __restrict__ out) {
    const int lc = blockIdx.x, hl = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    const int t0 = (c0 + lc) * WY_CH, len = min(WY_CH, T - t0);
    __shared__ __align__(16) __half Kh[WY_M][GDP_D + 8];
    __shared__ __align__(16) __half Kt[GDP_D][WY_M + 8];
    __shared__ __align__(16) __half Vh[WY_M][GDP_V];
    __shared__ __align__(16) __half Ainv_h[WY_M][WY_M + 8];
    __shared__ float A[WY_M][WY_M + 1];
    __shared__ float beta[WY_M], lg[WY_M], elg[WY_M];

    for (int m = wave; m < WY_M; m += 8) {
        const int lt = m / 3, s = m % 3;
        if (lt < len) {
            const size_t ri = (size_t) (t0 + lt) * HL + hl;
            if constexpr (REC_H) {
                const RecH* r = static_cast<const RecH*>(rec) + ri;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int d = lane + 32 * u;
                    const __half h = r->v[GDP_D + s * GDP_D + d];
                    Kh[m][d] = h; Kt[d][m] = h;
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int d = lane + 32 * u;
                    Vh[m][d] = r->v[GDP_D * (1 + GDP_R) + s * GDP_V + d];
                }
                if (!lane) beta[m] = r->bg[s];
            } else {
                const float* r = static_cast<const float*>(rec) + ri * GREC;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int d = lane + 32 * u;
                    const __half h = __float2half(r[GDP_D + s * GDP_D + d]);
                    Kh[m][d] = h; Kt[d][m] = h;
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int d = lane + 32 * u;
                    Vh[m][d] = __float2half(r[GDP_D * (1 + GDP_R) + s * GDP_V + d]);
                }
                if (!lane) beta[m] = r[GDP_NCH + s];
            }
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) { const int d = lane + 32 * u; Kh[m][d] = __float2half(0.f); Kt[d][m] = __float2half(0.f); }
#pragma unroll
            for (int u = 0; u < 2; ++u) Vh[m][lane + 32 * u] = __float2half(0.f);
            if (!lane) beta[m] = 0.f;
        }
    }
    if (tid < 32) {
        float gd = 1.f;
        if (tid < len) {
            const size_t ri = (size_t) (t0 + tid) * HL + hl;
            gd = REC_H ? static_cast<const RecH*>(rec)[ri].bg[GDP_R] : static_cast<const float*>(rec)[ri * GREC + GDP_NCH + GDP_R];
        }
        float lv = (tid < len) ? logf(fmaxf(gd, 1e-30f)) : 0.f;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const float add = __shfl_up_sync(0xffffffffu, lv, d);
            if (tid >= d && tid < WY_CH) lv += add;
        }
        if (tid < WY_CH) {
            lg[3 * tid] = lv; lg[3 * tid + 1] = lv; lg[3 * tid + 2] = lv;
            const float e = expf(lv);
            elg[3 * tid] = e; elg[3 * tid + 1] = e; elg[3 * tid + 2] = e;
        }
    }
    __syncthreads();
    if (wave < 6) {
        const int bm = (wave == 0) ? 0 : (wave < 3) ? 1 : 2;
        const int bn = (wave == 0) ? 0 : (wave < 3) ? (wave - 1) : (wave - 3);
        float acc[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < GDP_D / 16; ++kk)
            mma_16x16_f16(acc, &Kh[bm * 16][kk * 16], GDP_D + 8, &Kh[bn * 16][kk * 16], GDP_D + 8, lane);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int j0 = bn * 16 + nt * 8 + 2 * c4;
            const int m0 = bm * 16 + g, m1 = m0 + 8;
            A[m0][j0]     = (j0 < m0) ? (beta[m0] * expf(lg[m0] - lg[j0]) * acc[nt][0]) : (j0 == m0 ? 1.f : 0.f);
            A[m0][j0 + 1] = (j0 + 1 < m0) ? (beta[m0] * expf(lg[m0] - lg[j0 + 1]) * acc[nt][1]) : (j0 + 1 == m0 ? 1.f : 0.f);
            A[m1][j0]     = (j0 < m1) ? (beta[m1] * expf(lg[m1] - lg[j0]) * acc[nt][2]) : (j0 == m1 ? 1.f : 0.f);
            A[m1][j0 + 1] = (j0 + 1 < m1) ? (beta[m1] * expf(lg[m1] - lg[j0 + 1]) * acc[nt][3]) : (j0 + 1 == m1 ? 1.f : 0.f);
        }
    }
    __syncthreads();
    if (wave < 3 && lane < 16) {
        const int b = wave * 16;
        float col[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) col[i] = (i == lane) ? 1.f : 0.f;
        for (int i = 1; i < 16; ++i) {
            if (lane < i) {
                float s = -A[b + i][b + lane];
                for (int k = lane + 1; k < i; ++k) s -= A[b + i][b + k] * col[k];
                col[i] = s; A[b + i][b + lane] = s;
            }
        }
    }
    __syncthreads();
    {
        const int r = tid >> 4, c = tid & 15;
        float s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (int k = 0; k <= r; ++k) {
            const float i1 = A[16 + r][16 + k], i2 = A[32 + r][32 + k];
            s1 += i1 * A[16 + k][c];
            s2 += i2 * A[32 + k][16 + c];
            s3 += i2 * A[32 + k][c];
        }
        Ainv_h[r][c] = __float2half(s1);
        Ainv_h[r][16 + c] = __float2half(s2);
        Ainv_h[32 + r][c] = __float2half(s3);
    }
    __syncthreads();
    {
        const int r = tid >> 4, c = tid & 15;
        float x10 = 0.f, x21 = 0.f, y20 = -__half2float(Ainv_h[32 + r][c]);
        for (int k = c; k < 16; ++k) {
            x10 -= __half2float(Ainv_h[r][k]) * A[k][c];
            x21 -= __half2float(Ainv_h[r][16 + k]) * A[16 + k][16 + c];
        }
        for (int k = 0; k < 16; ++k) y20 += __half2float(Ainv_h[r][16 + k]) * __half2float(Ainv_h[k][c]);
        A[16 + r][c] = x10; A[32 + r][16 + c] = x21; Ainv_h[32 + r][c] = __float2half(y20);
    }
    __syncthreads();
    {
        const int r = tid >> 4, c = tid & 15;
        float x20 = 0.f;
        for (int k = c; k < 16; ++k) x20 += __half2float(Ainv_h[32 + r][k]) * A[k][c];
        A[32 + r][c] = x20;
    }
    WyChunk* wc = out + ((size_t) lc * HL + hl);
    const float lg_end = lg[WY_M - 1];
    if (tid == 0) wc->gend = expf(lg_end);
    for (int idx = tid; idx < GDP_D * WY_M; idx += 256) {
        const int d = idx / WY_M, m = idx - d * WY_M;
        wc->Kd[idx] = __float2half(__half2float(Kt[d][m]) * expf(lg_end - lg[m]));
    }
    __syncthreads();
    for (int idx = tid; idx < WY_M * WY_M; idx += 256) {
        const int m = idx / WY_M, j = idx - m * WY_M;
        Ainv_h[m][j] = (j <= m) ? __float2half(A[m][j] * beta[j] * elg[j]) : __float2half(0.f);
    }
    __syncthreads();
    // W[48][128] = (Ainv * beta * elg) * Kh  (B = Kh^T col-major = K^T -> wait: mma computes A * B^T, so pass Kt? NO: Kh[n][k] -> sum_k A[m][k] * Kh[n][k] = (A * Kh^T)!)
    // WAIT: W = Ainv_scaled * K, where K is [48][128], so W[m][d] = sum_k Ainv[m][k] * K[k][d] = sum_k Ainv[m][k] * Kt[d][k] -> pass Bp = &Kt[wave*16][kk*16]!
#pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        float acc[2][4] = {};
        for (int kk = 0; kk <= mt; ++kk)
            mma_16x16_f16(acc, &Ainv_h[mt * 16][kk * 16], WY_M + 8, &Kt[wave * 16][kk * 16], WY_M + 8, lane);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int d0 = wave * 16 + nt * 8 + 2 * c4;
            const int m0 = mt * 16 + g, m1 = m0 + 8;
            wc->W[m0 * GDP_D + d0] = __float2half(acc[nt][0]);
            wc->W[m0 * GDP_D + d0 + 1] = __float2half(acc[nt][1]);
            wc->W[m1 * GDP_D + d0] = __float2half(acc[nt][2]);
            wc->W[m1 * GDP_D + d0 + 1] = __float2half(acc[nt][3]);
        }
    }
    __syncthreads();
    for (int idx = tid; idx < WY_M * WY_M; idx += 256) {
        const int m = idx / WY_M, j = idx - m * WY_M;
        Ainv_h[m][j] = (j <= m) ? __float2half(A[m][j] * beta[j]) : __float2half(0.f);
    }
    // Vt stored in Kh (unused after W except QK uses Kh! WAIT: save Vt in Ainv_h? No, read Vh^T into Kt? Better: transpose Vh into Kt after Kd written!)
    __syncthreads();
    // Transpose Vh[48][64] -> Vt[64][48] inside Kt[0..63][0..47] (Kd already written to wc->Kd, and W already done!)
    for (int idx = tid; idx < WY_M * GDP_V; idx += 256) {
        const int m = idx / GDP_V, d = idx - m * GDP_V;
        Kt[d][m] = Vh[m][d];
    }
    __syncthreads();
    for (int tile = wave; tile < 12; tile += 8) {
        const int mt = tile >> 2, nt_v = tile & 3;
        float acc[2][4] = {};
        for (int kk = 0; kk <= mt; ++kk)
            mma_16x16_f16(acc, &Ainv_h[mt * 16][kk * 16], WY_M + 8, &Kt[nt_v * 16][kk * 16], WY_M + 8, lane);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int d0 = nt_v * 16 + nt * 8 + 2 * c4;
            const int m0 = mt * 16 + g, m1 = m0 + 8;
            wc->U[m0 * GDP_V + d0] = __float2half(acc[nt][0]);
            wc->U[m0 * GDP_V + d0 + 1] = __float2half(acc[nt][1]);
            wc->U[m1 * GDP_V + d0] = __float2half(acc[nt][2]);
            wc->U[m1 * GDP_V + d0 + 1] = __float2half(acc[nt][3]);
        }
    }
    const float qscale = rsqrtf((float) GDP_D);
    __half (*Qh)[GDP_D + 8] = reinterpret_cast<__half(*)[GDP_D + 8]>(&Vh[0][0]);
    __syncthreads();
    for (int t = wave; t < WY_CH; t += 8) {
        const float lqt = lg[3 * t + 2], qg = expf(lqt) * qscale;
        if (t < len) {
            const size_t ri = (size_t) (t0 + t) * HL + hl;
            if constexpr (REC_H) {
                const RecH* r = static_cast<const RecH*>(rec) + ri;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const __half qh = r->v[lane + 32 * u];
                    Qh[t][lane + 32 * u] = qh;
                    wc->Qd[t * GDP_D + lane + 32 * u] = __float2half(__half2float(qh) * qg);
                }
            } else {
                const float* r = static_cast<const float*>(rec) + ri * GREC;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float qv = r[lane + 32 * u];
                    Qh[t][lane + 32 * u] = __float2half(qv);
                    wc->Qd[t * GDP_D + lane + 32 * u] = __float2half(qv * qg);
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) { Qh[t][lane + 32 * u] = __float2half(0.f); wc->Qd[t * GDP_D + lane + 32 * u] = __float2half(0.f); }
        }
    }
    __syncthreads();
    if (wave < 3) {
        float acc[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < GDP_D / 16; ++kk)
            mma_16x16_f16(acc, &Qh[0][kk * 16], GDP_D + 8, &Kh[wave * 16][kk * 16], GDP_D + 8, lane);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int j0 = wave * 16 + nt * 8 + 2 * c4;
            const int lt0 = g, lt1 = g + 8;
            wc->QK[lt0 * WY_M + j0]     = (lt0 < len && j0 <= 3 * lt0 + 2) ? __float2half(acc[nt][0] * expf(lg[3 * lt0 + 2] - lg[j0]) * qscale) : __float2half(0.f);
            wc->QK[lt0 * WY_M + j0 + 1] = (lt0 < len && j0 + 1 <= 3 * lt0 + 2) ? __float2half(acc[nt][1] * expf(lg[3 * lt0 + 2] - lg[j0 + 1]) * qscale) : __float2half(0.f);
            wc->QK[lt1 * WY_M + j0]     = (lt1 < len && j0 <= 3 * lt1 + 2) ? __float2half(acc[nt][2] * expf(lg[3 * lt1 + 2] - lg[j0]) * qscale) : __float2half(0.f);
            wc->QK[lt1 * WY_M + j0 + 1] = (lt1 < len && j0 + 1 <= 3 * lt1 + 2) ? __float2half(acc[nt][3] * expf(lg[3 * lt1 + 2] - lg[j0 + 1]) * qscale) : __float2half(0.f);
        }
    }
}

// 4-way V split (16 cols/block, 32 blocks x 128 threads): fills all 28 RTX 3060 SMs (vs 16 blocks leaving 12 idle),
// batches W+Qd and Kd+QK loads, cuts barriers per chunk from 8 to 4.
__global__ void __launch_bounds__(128) k_wy_scan3_v16(const WyChunk* __restrict__ wy, int HL, int T, int c0, int NC_sub,
                                                       const float* __restrict__ st_in, float* __restrict__ st_out, float* __restrict__ O) {
    const int hl = blockIdx.x >> 2, vh = blockIdx.x & 3;
    const int tid = threadIdx.x, lane = tid & 31, wm = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    __shared__ float S[GDP_D][16];
    __shared__ __align__(16) __half St_h[16][GDP_D + 8];
    __shared__ __align__(16) __half Dt_h[16][WY_M + 8];
    __shared__ union {
        struct {
            __align__(16) __half W[WY_M][GDP_D + 8];
            __align__(16) __half Qd[WY_CH][GDP_D + 8];
        } a;
        struct {
            __align__(16) __half Kd[GDP_D][WY_M + 8];
            __align__(16) __half QK[WY_CH][WY_M + 8];
        } b;
    } tile;
    const size_t sbase = (size_t) hl * GDP_D * GDP_V + vh * 16;
    for (int idx = tid; idx < GDP_D * 16; idx += 128) {
        const int r = idx >> 4, col = idx & 15;
        const float v = st_in[sbase + (size_t) r * GDP_V + col];
        S[r][col] = v; St_h[col][r] = __float2half(v);
    }
    __syncthreads();
    for (int lc = 0; lc < NC_sub; ++lc) {
        const WyChunk* wc = wy + ((size_t) lc * HL + hl);
        const float g_end = wc->gend;
        // 1. Load W[48][128] + Qd[16][128] together
        for (int i = tid; i < WY_M * (GDP_D / 8); i += 128) {
            const int r = i >> 4, c = (i & 15) * 8;
            *reinterpret_cast<uint4*>(&tile.a.W[r][c]) = *reinterpret_cast<const uint4*>(wc->W + r * GDP_D + c);
        }
        for (int i = tid; i < WY_CH * (GDP_D / 8); i += 128) {
            const int r = i >> 4, c = (i & 15) * 8;
            *reinterpret_cast<uint4*>(&tile.a.Qd[r][c]) = *reinterpret_cast<const uint4*>(wc->Qd + r * GDP_D + c);
        }
        __syncthreads();
        if (wm < 3) {
            float acc[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < GDP_D / 16; ++kk)
                mma_16x16_f16(acc, &tile.a.W[wm * 16][kk * 16], GDP_D + 8, &St_h[0][kk * 16], GDP_D + 8, lane);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8 + 2 * c4;
                const int m0 = wm * 16 + g, m1 = m0 + 8;
                Dt_h[col0][m0]     = __float2half(__half2float(wc->U[m0 * GDP_V + vh * 16 + col0]) - acc[nt][0]);
                Dt_h[col0 + 1][m0] = __float2half(__half2float(wc->U[m0 * GDP_V + vh * 16 + col0 + 1]) - acc[nt][1]);
                Dt_h[col0][m1]     = __float2half(__half2float(wc->U[m1 * GDP_V + vh * 16 + col0]) - acc[nt][2]);
                Dt_h[col0 + 1][m1] = __float2half(__half2float(wc->U[m1 * GDP_V + vh * 16 + col0 + 1]) - acc[nt][3]);
            }
        } else {
            float oacc[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < GDP_D / 16; ++kk)
                mma_16x16_f16(oacc, &tile.a.Qd[0][kk * 16], GDP_D + 8, &St_h[0][kk * 16], GDP_D + 8, lane);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = vh * 16 + nt * 8 + 2 * c4;
                const int t0 = (c0 + lc) * WY_CH + g, t1 = t0 + 8;
                if (t0 < T) { O[(size_t) t0 * HL * GDP_V + hl * GDP_V + col0] = oacc[nt][0]; O[(size_t) t0 * HL * GDP_V + hl * GDP_V + col0 + 1] = oacc[nt][1]; }
                if (t1 < T) { O[(size_t) t1 * HL * GDP_V + hl * GDP_V + col0] = oacc[nt][2]; O[(size_t) t1 * HL * GDP_V + hl * GDP_V + col0 + 1] = oacc[nt][3]; }
            }
        }
        __syncthreads();
        // 2. Load Kd[128][48] + QK[16][48] together
        for (int i = tid; i < GDP_D * (WY_M / 8); i += 128) {
            const int r = i / 6, c = (i - r * 6) * 8;
            *reinterpret_cast<uint4*>(&tile.b.Kd[r][c]) = *reinterpret_cast<const uint4*>(wc->Kd + r * WY_M + c);
        }
        if (tid < WY_CH * (WY_M / 8)) {
            const int r = tid / 6, c = (tid - r * 6) * 8;
            *reinterpret_cast<uint4*>(&tile.b.QK[r][c]) = *reinterpret_cast<const uint4*>(wc->QK + r * WY_M + c);
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int d0 = wm * 32 + mt * 16;
            float sacc[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < WY_M / 16; ++kk)
                mma_16x16_f16(sacc, &tile.b.Kd[d0][kk * 16], WY_M + 8, &Dt_h[0][kk * 16], WY_M + 8, lane);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8 + 2 * c4;
                const int r0 = d0 + g, r1 = r0 + 8;
                const float nv00 = g_end * S[r0][col0]     + sacc[nt][0];
                const float nv01 = g_end * S[r0][col0 + 1] + sacc[nt][1];
                const float nv10 = g_end * S[r1][col0]     + sacc[nt][2];
                const float nv11 = g_end * S[r1][col0 + 1] + sacc[nt][3];
                S[r0][col0] = nv00; St_h[col0][r0] = __float2half(nv00);
                S[r0][col0 + 1] = nv01; St_h[col0 + 1][r0] = __float2half(nv01);
                S[r1][col0] = nv10; St_h[col0][r1] = __float2half(nv10);
                S[r1][col0 + 1] = nv11; St_h[col0 + 1][r1] = __float2half(nv11);
            }
        }
        if (wm == 0) {
            float oi[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < WY_M / 16; ++kk)
                mma_16x16_f16(oi, &tile.b.QK[0][kk * 16], WY_M + 8, &Dt_h[0][kk * 16], WY_M + 8, lane);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = vh * 16 + nt * 8 + 2 * c4;
                const int t0 = (c0 + lc) * WY_CH + g, t1 = t0 + 8;
                if (t0 < T) { O[(size_t) t0 * HL * GDP_V + hl * GDP_V + col0] += oi[nt][0]; O[(size_t) t0 * HL * GDP_V + hl * GDP_V + col0 + 1] += oi[nt][1]; }
                if (t1 < T) { O[(size_t) t1 * HL * GDP_V + hl * GDP_V + col0] += oi[nt][2]; O[(size_t) t1 * HL * GDP_V + hl * GDP_V + col0 + 1] += oi[nt][3]; }
            }
        }
        __syncthreads();
    }
    for (int idx = tid; idx < GDP_D * 16; idx += 128) {
        const int r = idx >> 4, col = idx & 15;
        st_out[sbase + (size_t) r * GDP_V + col] = S[r][col];
    }
}

__global__ void __launch_bounds__(256) k_wy_scan3(const WyChunk* __restrict__ wy, int HL, int T, int c0, int NC_sub,
                                                   const float* __restrict__ st_in, float* __restrict__ st_out, float* __restrict__ O) {
    const int hl = blockIdx.x >> 1, vh = blockIdx.x & 1;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave >> 1, wn = wave & 1;
    const int g = lane >> 2, c4 = lane & 3;
    __shared__ float S[GDP_D][32];
    __shared__ __align__(16) __half St_h[32][GDP_D + 8];
    __shared__ __align__(16) __half Dt_h[32][WY_M + 8];
    __shared__ union {
        __align__(16) __half W[WY_M][GDP_D + 8];
        __align__(16) __half Kd[GDP_D][WY_M + 8];
        __align__(16) __half Qd[WY_CH][GDP_D + 8];
        __align__(16) __half QK[WY_CH][WY_M + 8];
    } tile;
    const size_t sbase = (size_t) hl * GDP_D * GDP_V + vh * 32;
    for (int idx = tid; idx < GDP_D * 32; idx += 256) {
        const int r = idx >> 5, col = idx & 31;
        const float v = st_in[sbase + (size_t) r * GDP_V + col];
        S[r][col] = v; St_h[col][r] = __float2half(v);
    }
    __syncthreads();
    for (int lc = 0; lc < NC_sub; ++lc) {
        const WyChunk* wc = wy + ((size_t) lc * HL + hl);
        const float g_end = wc->gend;
        // 1. Load W[48][128] -> tile.W
        for (int i = tid; i < WY_M * (GDP_D / 8); i += 256) {
            const int r = i >> 4, c = (i & 15) * 8;
            *reinterpret_cast<uint4*>(&tile.W[r][c]) = *reinterpret_cast<const uint4*>(wc->W + r * GDP_D + c);
        }
        __syncthreads();
        if (wm < 3) {
            float acc[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < GDP_D / 16; ++kk)
                mma_16x16_f16(acc, &tile.W[wm * 16][kk * 16], GDP_D + 8, &St_h[wn * 16][kk * 16], GDP_D + 8, lane);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = wn * 16 + nt * 8 + 2 * c4;
                const int m0 = wm * 16 + g, m1 = m0 + 8;
                Dt_h[col0][m0]     = __float2half(__half2float(wc->U[m0 * GDP_V + vh * 32 + col0]) - acc[nt][0]);
                Dt_h[col0 + 1][m0] = __float2half(__half2float(wc->U[m0 * GDP_V + vh * 32 + col0 + 1]) - acc[nt][1]);
                Dt_h[col0][m1]     = __float2half(__half2float(wc->U[m1 * GDP_V + vh * 32 + col0]) - acc[nt][2]);
                Dt_h[col0 + 1][m1] = __float2half(__half2float(wc->U[m1 * GDP_V + vh * 32 + col0 + 1]) - acc[nt][3]);
            }
        }
        __syncthreads();
        // 2. Load Qd[16][128] -> tile.Qd
        for (int i = tid; i < WY_CH * (GDP_D / 8); i += 256) {
            const int r = i >> 4, c = (i & 15) * 8;
            *reinterpret_cast<uint4*>(&tile.Qd[r][c]) = *reinterpret_cast<const uint4*>(wc->Qd + r * GDP_D + c);
        }
        __syncthreads();
        if (wm == 3) {
            float oacc[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < GDP_D / 16; ++kk)
                mma_16x16_f16(oacc, &tile.Qd[0][kk * 16], GDP_D + 8, &St_h[wn * 16][kk * 16], GDP_D + 8, lane);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = vh * 32 + wn * 16 + nt * 8 + 2 * c4;
                const int t0 = (c0 + lc) * WY_CH + g, t1 = t0 + 8;
                if (t0 < T) { O[(size_t) t0 * HL * GDP_V + hl * GDP_V + col0] = oacc[nt][0]; O[(size_t) t0 * HL * GDP_V + hl * GDP_V + col0 + 1] = oacc[nt][1]; }
                if (t1 < T) { O[(size_t) t1 * HL * GDP_V + hl * GDP_V + col0] = oacc[nt][2]; O[(size_t) t1 * HL * GDP_V + hl * GDP_V + col0 + 1] = oacc[nt][3]; }
            }
        }
        __syncthreads();
        // 3. Load Kd[128][48] -> tile.Kd
        for (int i = tid; i < GDP_D * (WY_M / 8); i += 256) {
            const int r = i / 6, c = (i - r * 6) * 8;
            *reinterpret_cast<uint4*>(&tile.Kd[r][c]) = *reinterpret_cast<const uint4*>(wc->Kd + r * WY_M + c);
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int d0 = wm * 32 + mt * 16;
            float sacc[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < WY_M / 16; ++kk)
                mma_16x16_f16(sacc, &tile.Kd[d0][kk * 16], WY_M + 8, &Dt_h[wn * 16][kk * 16], WY_M + 8, lane);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = wn * 16 + nt * 8 + 2 * c4;
                const int r0 = d0 + g, r1 = r0 + 8;
                const float nv00 = g_end * S[r0][col0]     + sacc[nt][0];
                const float nv01 = g_end * S[r0][col0 + 1] + sacc[nt][1];
                const float nv10 = g_end * S[r1][col0]     + sacc[nt][2];
                const float nv11 = g_end * S[r1][col0 + 1] + sacc[nt][3];
                S[r0][col0] = nv00; St_h[col0][r0] = __float2half(nv00);
                S[r0][col0 + 1] = nv01; St_h[col0 + 1][r0] = __float2half(nv01);
                S[r1][col0] = nv10; St_h[col0][r1] = __float2half(nv10);
                S[r1][col0 + 1] = nv11; St_h[col0 + 1][r1] = __float2half(nv11);
            }
        }
        __syncthreads();
        // 4. Load QK[16][48] -> tile.QK
        if (tid < WY_CH * (WY_M / 8)) {
            const int r = tid / 6, c = (tid - r * 6) * 8;
            *reinterpret_cast<uint4*>(&tile.QK[r][c]) = *reinterpret_cast<const uint4*>(wc->QK + r * WY_M + c);
        }
        __syncthreads();
        if (wm == 0) {
            float oi[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < WY_M / 16; ++kk)
                mma_16x16_f16(oi, &tile.QK[0][kk * 16], WY_M + 8, &Dt_h[wn * 16][kk * 16], WY_M + 8, lane);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = vh * 32 + wn * 16 + nt * 8 + 2 * c4;
                const int t0 = (c0 + lc) * WY_CH + g, t1 = t0 + 8;
                if (t0 < T) { O[(size_t) t0 * HL * GDP_V + hl * GDP_V + col0] += oi[nt][0]; O[(size_t) t0 * HL * GDP_V + hl * GDP_V + col0 + 1] += oi[nt][1]; }
                if (t1 < T) { O[(size_t) t1 * HL * GDP_V + hl * GDP_V + col0] += oi[nt][2]; O[(size_t) t1 * HL * GDP_V + hl * GDP_V + col0 + 1] += oi[nt][3]; }
            }
        }
        __syncthreads();
    }
    for (int idx = tid; idx < GDP_D * 32; idx += 256) {
        const int r = idx >> 5, col = idx & 31;
        st_out[sbase + (size_t) r * GDP_V + col] = S[r][col];
    }
}

// Fast sm_86 Tensor Core attention with INT8 Q*K^T (mma_s8_16832) + cp.async double-buffered K/V?
// Wait: start with cp.async K/V + INT8 Q*K^T (half SMEM for K, ZERO pack_h2 dequant on K, 2.2x faster TC!)
template <int HQ>
__global__ void __launch_bounds__(256) k_attn_part_mma_s8(const float* __restrict__ proj, int ldp, const int* __restrict__ sel,
                                                          KvMap km, float* __restrict__ pm, float* __restrict__ pl,
                                                          float* __restrict__ po, int nchunk) {
    const int t = blockIdx.y, c = blockIdx.x;
    const int n = sel ? min(IDX_TOPK, km.pos(t) + 1) : km.pos(t) + 1;
    const int rs = km.sl(t);
    const int p0 = c * ATT_CH;
    const size_t pidx = ((size_t) t * nchunk + c) * HQ;
    if (p0 >= n) {
        if (threadIdx.x < HQ) { pm[pidx + threadIdx.x] = -INFINITY; pl[pidx + threadIdx.x] = 0.f; }
        return;
    }
    const int cnt = min(ATT_CH, n - p0);
    __shared__ __align__(16) int8_t Qsm_q[16][MQA_D];
    __shared__ float Qsm_d[16][MQA_D / 32];
    __shared__ __align__(16) __half Psm[16][ATT_CH + 8];
    __shared__ union {
        struct {
            __align__(16) int8_t K[2][ATT_CH][64];
            float Kd[2][ATT_CH][2];
        } k;
        __align__(16) __half V[MQA_D][32 + 8];
    } kvsm;
    __shared__ float s[HQ][ATT_CH];
    __shared__ float mh[16], lh[16];
    __shared__ int pos[ATT_CH];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid < cnt) {
        const int p = sel ? sel[(size_t) t * IDX_TOPK + p0 + tid] : p0 + tid;
        pos[tid] = km.bank.sparse ? t * IDX_TOPK + p0 + tid : km.bank.staged ? p : (int) km.phys(rs, p);
    }
    // Quantize HQ query rows (8 blocks of 32 per row) to Q8_0 in shared memory
    for (int bi = w; bi < HQ * 8; bi += 8) {
        const int h = bi >> 3, blk = bi & 7;
        const float v = proj[(size_t) t * ldp + h * MQA_D + blk * 32 + lane];
        const float am = warp_max(fabsf(v));
        const float inv = am > 0.f ? 127.f / am : 0.f;
        Qsm_q[h][blk * 32 + lane] = (int8_t) __float2int_rn(v * inv);
        if (!lane) Qsm_d[h][blk] = am * (1.f / 127.f) * (1.f / 16.f);
    }
    if (HQ < 16) {
        for (int i = tid; i < (16 - HQ) * (MQA_D / 16); i += 256) {
            const int r = HQ + (i >> 4), col = (i & 15) * 16;
            *reinterpret_cast<uint4*>(&Qsm_q[r][col]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < (16 - HQ) * 8) Qsm_d[HQ + (tid >> 3)][tid & 7] = 0.f;
    }
    __syncthreads();
    auto load_k = [&](int st, int k0) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int r = idx >> 2, q = (idx & 3) * 16;
            const bool ok = r < cnt;
            const int p = ok ? pos[r] : 0;
            const ValueBlock* blk = (ok && km.bank.end) ? km.values(p) : nullptr;
            const int8_t* kr = ok ? (blk ? blk->k[p % KV_PAGE] : km.kq + (size_t) p * MQA_D) : nullptr;
            cp_async_16(&kvsm.k.K[st][r][q], ok ? (kr + k0 + q) : Qsm_q[0], ok);
            if (!(q & 16)) {
                const __half* dr = ok ? (blk ? blk->kd[p % KV_PAGE] : km.kd + (size_t) p * (MQA_D / 32)) : nullptr;
                kvsm.k.Kd[st][r][q >> 5] = ok ? __half2float(__ldg(dr + ((k0 + q) >> 5))) : 0.f;
            }
        }
        cp_async_commit();
    };
    const int g = lane >> 2, c4 = lane & 3;
    float qk[2][4] = {};
    load_k(0, 0);
    cp_async_wait<0>();
    __syncthreads();
    for (int st = 0; st < MQA_D / 64; ++st) {
        const int cur = st & 1, nxt = cur ^ 1;
        if (st + 1 < MQA_D / 64) load_k(nxt, (st + 1) * 64);
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const int ko = kb * 32, gblk = st * 2 + kb;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&Qsm_q[g][st * 64 + ko + 4 * c4]);
            a[1] = *reinterpret_cast<const uint32_t*>(&Qsm_q[g + 8][st * 64 + ko + 4 * c4]);
            a[2] = *reinterpret_cast<const uint32_t*>(&Qsm_q[g][st * 64 + ko + 16 + 4 * c4]);
            a[3] = *reinterpret_cast<const uint32_t*>(&Qsm_q[g + 8][st * 64 + ko + 16 + 4 * c4]);
            const float qd0 = Qsm_d[g][gblk], qd1 = Qsm_d[g + 8][gblk];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int rn = w * 16 + nt * 8;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&kvsm.k.K[cur][rn + g][ko + 4 * c4]);
                b[1] = *reinterpret_cast<const uint32_t*>(&kvsm.k.K[cur][rn + g][ko + 16 + 4 * c4]);
                int id[4] = {0, 0, 0, 0};
                mma_s8_16832(id, a, b);
                const float kd0 = kvsm.k.Kd[cur][rn + 2 * c4][kb];
                const float kd1 = kvsm.k.Kd[cur][rn + 2 * c4 + 1][kb];
                qk[nt][0] += (float) id[0] * (qd0 * kd0);
                qk[nt][1] += (float) id[1] * (qd0 * kd1);
                qk[nt][2] += (float) id[2] * (qd1 * kd0);
                qk[nt][3] += (float) id[3] * (qd1 * kd1);
            }
        }
        if (st + 1 < MQA_D / 64) cp_async_wait<0>();
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = w * 16 + nt * 8 + 2 * c4;
        if (g < HQ) { s[g][col] = qk[nt][0]; s[g][col + 1] = qk[nt][1]; }
        if (g + 8 < HQ) { s[g + 8][col] = qk[nt][2]; s[g + 8][col + 1] = qk[nt][3]; }
    }
    __syncthreads();
    for (int h = w; h < HQ; h += 8) {
        float m = -INFINITY;
        for (int i = lane; i < cnt; i += 32) m = fmaxf(m, s[h][i]);
        m = warp_max(m);
        float l = 0.f;
        for (int i = lane; i < ATT_CH; i += 32) {
            const float e = (i < cnt) ? expf(s[h][i] - m) : 0.f;
            Psm[h][i] = __float2half(e);
            l += e;
        }
        l = warp_sum(l);
        if (!lane) { mh[h] = m; lh[h] = l; }
    }
    if (HQ < 16) {
        for (int h = HQ + w; h < 16; h += 8)
            for (int i = lane; i < ATT_CH; i += 32) Psm[h][i] = __float2half(0.f);
    }
    __syncthreads();
    float oacc[4][4] = {};
    for (int k0 = 0; k0 < cnt; k0 += 32) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int r = idx >> 4, col = (idx & 15) * 16;
            if (k0 + r < cnt) {
                const int p = pos[k0 + r];
                const ValueBlock* blk = km.bank.end ? km.values(p) : nullptr;
                const int8_t* vr = blk ? blk->v[p % KV_PAGE] : km.vq + (size_t) p * MQA_D;
                const __half* dr = blk ? blk->vd[p % KV_PAGE] : km.vd + (size_t) p * (MQA_D / 32);
                const int4 raw = __ldg(reinterpret_cast<const int4*>(vr + col));
                const float dd = __half2float(__ldg(dr + (col >> 5)));
                const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
                for (int j = 0; j < 16; ++j) kvsm.V[col + j][r] = __float2half((float) b[j] * dd);
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) kvsm.V[col + j][r] = __float2half(0.f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a[4], rr[4];
            ldsm_x4(a, &Psm[lane & 15][k0 + kk * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldsm_x4(rr, &kvsm.V[w * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                const uint32_t b0[2] = {rr[0], rr[1]}, b1[2] = {rr[2], rr[3]};
                mma_f16(oacc[2 * np], a, b0);
                mma_f16(oacc[2 * np + 1], a, b1);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = w * 32 + nt * 8 + 2 * c4;
        if (g < HQ) {
            po[(pidx + g) * MQA_D + col] = oacc[nt][0];
            po[(pidx + g) * MQA_D + col + 1] = oacc[nt][1];
        }
        if (g + 8 < HQ) {
            po[(pidx + g + 8) * MQA_D + col] = oacc[nt][2];
            po[(pidx + g + 8) * MQA_D + col + 1] = oacc[nt][3];
        }
    }
    if (tid < HQ) { pm[pidx + tid] = mh[tid]; pl[pidx + tid] = lh[tid]; }
}

// Fast sm_86 Tensor Core attention for q8 KV, ANY HQ <= 16 (covers TP3 cards HQ=5,6 AND MTP HQ=16!).
// Uses ldmatrix.x4 + mma.sync.m16n8k16.f16; ATT_CH=128, MQA_D=256, 256 threads (8 warps).
template <int HQ>
__global__ void __launch_bounds__(256) k_attn_part_mma(const float* __restrict__ proj, int ldp, const int* __restrict__ sel,
                                                       KvMap km, float* __restrict__ pm, float* __restrict__ pl,
                                                       float* __restrict__ po, int nchunk) {
    const int t = blockIdx.y, c = blockIdx.x;
    const int n = sel ? min(IDX_TOPK, km.pos(t) + 1) : km.pos(t) + 1;
    const int rs = km.sl(t);
    const int p0 = c * ATT_CH;
    const size_t pidx = ((size_t) t * nchunk + c) * HQ;
    if (p0 >= n) {
        if (threadIdx.x < HQ) { pm[pidx + threadIdx.x] = -INFINITY; pl[pidx + threadIdx.x] = 0.f; }
        return;
    }
    const int cnt = min(ATT_CH, n - p0);
    __shared__ __align__(16) __half Qsm[16][MQA_D + 8];
    __shared__ union {
        __align__(16) __half K[ATT_CH][64 + 8];
        __align__(16) __half Vrow[32][MQA_D + 8];
    } kvsm;
    __shared__ float s[HQ][ATT_CH];
    __shared__ float mh[16], lh[16];
    __shared__ int pos[ATT_CH];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid < cnt) {
        const int p = sel ? sel[(size_t) t * IDX_TOPK + p0 + tid] : p0 + tid;
        pos[tid] = km.bank.sparse ? t * IDX_TOPK + p0 + tid : km.bank.staged ? p : (int) km.phys(rs, p);
    }
    for (int i = tid; i < 16 * (MQA_D / 8); i += 256) {
        const int r = i >> 5, col = (i & 31) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r < HQ) {
            const float4* src = reinterpret_cast<const float4*>(proj + (size_t) t * ldp + r * MQA_D + col);
            const float4 f0 = src[0], f1 = src[1];
            const float sc = 1.f / 16.f;
            v = make_uint4(pack_h2(f0.x*sc, f0.y*sc), pack_h2(f0.z*sc, f0.w*sc),
                           pack_h2(f1.x*sc, f1.y*sc), pack_h2(f1.z*sc, f1.w*sc));
        }
        *reinterpret_cast<uint4*>(&Qsm[r][col]) = v;
    }
    __syncthreads();
    float qk[2][4] = {};
    for (int k0 = 0; k0 < MQA_D; k0 += 64) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int r = idx >> 2, q = (idx & 3) * 16;
            uint4* dst = reinterpret_cast<uint4*>(&kvsm.K[r][q]);
            if (r < cnt) {
                const int p = pos[r];
                const ValueBlock* blk = km.bank.end ? km.values(p) : nullptr;
                const int8_t* kr = blk ? blk->k[p % KV_PAGE] : km.kq + (size_t) p * MQA_D;
                const __half* dr = blk ? blk->kd[p % KV_PAGE] : km.kd + (size_t) p * (MQA_D / 32);
                const int4 raw = __ldg(reinterpret_cast<const int4*>(kr + k0 + q));
                const float dd = __half2float(__ldg(dr + ((k0 + q) >> 5)));
                const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
                dst[0] = make_uint4(pack_h2(b[0]*dd, b[1]*dd), pack_h2(b[2]*dd, b[3]*dd), pack_h2(b[4]*dd, b[5]*dd), pack_h2(b[6]*dd, b[7]*dd));
                dst[1] = make_uint4(pack_h2(b[8]*dd, b[9]*dd), pack_h2(b[10]*dd, b[11]*dd), pack_h2(b[12]*dd, b[13]*dd), pack_h2(b[14]*dd, b[15]*dd));
            } else {
                dst[0] = make_uint4(0, 0, 0, 0); dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a[4], rr[4];
            ldsm_x4(a, &Qsm[lane & 15][k0 + kk * 16 + (lane >> 4) * 8]);
            ldsm_x4(rr, &kvsm.K[w * 16 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
            const uint32_t b0[2] = {rr[0], rr[1]}, b1[2] = {rr[2], rr[3]};
            mma_f16(qk[0], a, b0);
            mma_f16(qk[1], a, b1);
        }
        __syncthreads();
    }
    const int g = lane >> 2, c4 = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = w * 16 + nt * 8 + 2 * c4;
        if (g < HQ) { s[g][col] = qk[nt][0]; s[g][col + 1] = qk[nt][1]; }
        if (g + 8 < HQ) { s[g + 8][col] = qk[nt][2]; s[g + 8][col + 1] = qk[nt][3]; }
    }
    __syncthreads();
    for (int h = w; h < HQ; h += 8) {
        float m = -INFINITY;
        for (int i = lane; i < cnt; i += 32) m = fmaxf(m, s[h][i]);
        m = warp_max(m);
        float l = 0.f;
        for (int i = lane; i < ATT_CH; i += 32) {
            const float e = (i < cnt) ? expf(s[h][i] - m) : 0.f;
            Qsm[h][i] = __float2half(e);
            l += e;
        }
        l = warp_sum(l);
        if (!lane) { mh[h] = m; lh[h] = l; }
    }
    if (HQ < 16) {
        for (int h = HQ + w; h < 16; h += 8)
            for (int i = lane; i < ATT_CH; i += 32) Qsm[h][i] = __float2half(0.f);
    }
    __syncthreads();
    float oacc[4][4] = {};
    for (int k0 = 0; k0 < cnt; k0 += 32) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int r = idx >> 4, col = (idx & 15) * 16;
            uint4* dst = reinterpret_cast<uint4*>(&kvsm.Vrow[r][col]);
            if (k0 + r < cnt) {
                const int p = pos[k0 + r];
                const ValueBlock* blk = km.bank.end ? km.values(p) : nullptr;
                const int8_t* vr = blk ? blk->v[p % KV_PAGE] : km.vq + (size_t) p * MQA_D;
                const __half* dr = blk ? blk->vd[p % KV_PAGE] : km.vd + (size_t) p * (MQA_D / 32);
                const int4 raw = __ldg(reinterpret_cast<const int4*>(vr + col));
                const float dd = __half2float(__ldg(dr + (col >> 5)));
                const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
                dst[0] = make_uint4(pack_h2(b[0]*dd, b[1]*dd), pack_h2(b[2]*dd, b[3]*dd), pack_h2(b[4]*dd, b[5]*dd), pack_h2(b[6]*dd, b[7]*dd));
                dst[1] = make_uint4(pack_h2(b[8]*dd, b[9]*dd), pack_h2(b[10]*dd, b[11]*dd), pack_h2(b[12]*dd, b[13]*dd), pack_h2(b[14]*dd, b[15]*dd));
            } else {
                dst[0] = make_uint4(0, 0, 0, 0); dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a[4], rr[4];
            ldsm_x4(a, &Qsm[lane & 15][k0 + kk * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldsm_x4_trans(rr, &kvsm.Vrow[kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][w * 32 + np * 16 + ((lane >> 4) << 3)]);
                const uint32_t b0[2] = {rr[0], rr[1]}, b1[2] = {rr[2], rr[3]};
                mma_f16(oacc[2 * np], a, b0);
                mma_f16(oacc[2 * np + 1], a, b1);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = w * 32 + nt * 8 + 2 * c4;
        if (g < HQ) {
            po[(pidx + g) * MQA_D + col] = oacc[nt][0];
            po[(pidx + g) * MQA_D + col + 1] = oacc[nt][1];
        }
        if (g + 8 < HQ) {
            po[(pidx + g + 8) * MQA_D + col] = oacc[nt][2];
            po[(pidx + g + 8) * MQA_D + col + 1] = oacc[nt][3];
        }
    }
    if (tid < HQ) { pm[pidx + tid] = mh[tid]; pl[pidx + tid] = lh[tid]; }
}
// Fast sm_86 INT8 Tensor Core indexer scores (mma_s8_16832: 102 TOPS vs 45 TFLOPS f16, zero pack_h2 dequant!)
__global__ void __launch_bounds__(128) k_idx_scores_tc_s8(const float* __restrict__ iq, const float* __restrict__ iw, int ldw, float wscale,
                                                          float* __restrict__ sc, int ld_sc, KvMap km, int nr) {
    const int pos0 = km.pos0;
    __shared__ __align__(16) int8_t Ks[64][IDX_D];
    __shared__ float Kd[64][IDX_D / 32];
    __shared__ __align__(16) int8_t Qs[64][IDX_D];
    __shared__ float Qd[64][IDX_D / 32];
    __shared__ float ws[64];
    const int t0 = blockIdx.y * 64, p0 = blockIdx.x * 64;
    if (p0 > pos0 + t0 + 63) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c4 = lane & 3;
    {
        const int nmax = pos0 + min(t0 + 64, nr);
        for (int i = tid; i < 64 * (IDX_D / 16); i += 128) {
            const int r = i >> 3, c = (i & 7) * 16;
            const int p = p0 + r;
            const bool ok = p < nmax;
            const size_t ph = ok ? km.phys(km.slot, p) : 0;
            const int8_t* kp = ok ? km.idx(ph) + c : reinterpret_cast<const int8_t*>(ws);
            cp_async_16(&Ks[r][c], kp, ok);
            if (!(c & 16)) Kd[r][c >> 5] = ok ? __half2float(__ldg(km.scale(ph) + (c >> 5))) : 0.f;
        }
        cp_async_commit();
    }
    float score[8][4] = {};
    cp_async_wait<0>();
    for (int h = 0; h < IDX_H; ++h) {
        __syncthreads();
        for (int bi = warp; bi < 64 * 4; bi += 4) {
            const int r = bi >> 2, blk = bi & 3;
            const bool ok = t0 + r < nr;
            const float v = ok ? iq[((size_t) (t0 + r) * IDX_H + h) * IDX_D + blk * 32 + lane] : 0.f;
            const float am = warp_max(fabsf(v));
            const float inv = am > 0.f ? 127.f / am : 0.f;
            Qs[r][blk * 32 + lane] = (int8_t) __float2int_rn(v * inv);
            if (!lane) Qd[r][blk] = am * (1.f / 127.f);
        }
        if (tid < 64) ws[tid] = t0 + tid < nr ? iw[(size_t) (t0 + tid) * ldw + h] * wscale : 0.f;
        __syncthreads();
        float acc[8][4] = {};
#pragma unroll
        for (int blk = 0; blk < IDX_D / 32; ++blk) {
            const int ko = blk * 32;
            const int rm = warp * 16 + g;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&Qs[rm][ko + 4 * c4]);
            a[1] = *reinterpret_cast<const uint32_t*>(&Qs[rm + 8][ko + 4 * c4]);
            a[2] = *reinterpret_cast<const uint32_t*>(&Qs[rm][ko + 16 + 4 * c4]);
            a[3] = *reinterpret_cast<const uint32_t*>(&Qs[rm + 8][ko + 16 + 4 * c4]);
            const float qd0 = Qd[rm][blk], qd1 = Qd[rm + 8][blk];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int rn = nt * 8;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&Ks[rn + g][ko + 4 * c4]);
                b[1] = *reinterpret_cast<const uint32_t*>(&Ks[rn + g][ko + 16 + 4 * c4]);
                int id[4] = {0, 0, 0, 0};
                mma_s8_16832(id, a, b);
                const float kd0 = Kd[rn + 2 * c4][blk], kd1 = Kd[rn + 2 * c4 + 1][blk];
                acc[nt][0] += (float) id[0] * (qd0 * kd0);
                acc[nt][1] += (float) id[1] * (qd0 * kd1);
                acc[nt][2] += (float) id[2] * (qd1 * kd0);
                acc[nt][3] += (float) id[3] * (qd1 * kd1);
            }
        }
        const float w0 = ws[warp * 16 + g], w1 = ws[warp * 16 + g + 8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            score[nt][0] += fmaxf(acc[nt][0], 0.f) * w0;
            score[nt][1] += fmaxf(acc[nt][1], 0.f) * w0;
            score[nt][2] += fmaxf(acc[nt][2], 0.f) * w1;
            score[nt][3] += fmaxf(acc[nt][3], 0.f) * w1;
        }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int t = t0 + warp * 16 + g + half * 8;
        if (t >= nr) continue;
        const int n = min(pos0 + t + 1, ld_sc);
        float* row = sc + (size_t) t * ld_sc;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int p = p0 + nt * 8 + 2 * c4;
            if (p < n) row[p] = score[nt][2 * half];
            if (p + 1 < n) row[p + 1] = score[nt][2 * half + 1];
        }
    }
}

// Pack each query just once in the register order of ldmatrix.x4 for the A operand.
// Each warp handles 16 rows of one head, two adjacent half values per register.
__global__ void k_idx_pack_q(const float* iq, uint4* packed, int T) {
    const int group = blockIdx.x, h = blockIdx.y, lane = threadIdx.x & 31;
    const int row = group * 16 + (lane >> 2), kk = threadIdx.x >> 5;
    const int col = kk * 16 + 2 * (lane & 3);
    auto pair = [&](int r, int c) {
        if (r >= T) return 0u;
        const float* f = iq + ((size_t) r * IDX_H + h) * IDX_D + c;
        return pack_h2(f[0], f[1]);
    };
    packed[((group * IDX_H + h) * (IDX_D / 16) + kk) * 32 + lane] =
        make_uint4(pair(row, col), pair(row + 8, col), pair(row, col + 8), pair(row + 8, col + 8));
}

// Indexer scores of a prompt sub-batch on the tensor cores: sc[t][p] = sum_h w[t][h] * relu(q[t][h] . k[p]), p <= pos0 + t.
// One 64-row x 64-position tile per block (grid ceil(n / 64) x ceil(nr / 64)), 4 warps of 16 rows; fp16 operands, fp32 sums.
template <bool OPT = false, bool PACK = false>
__global__ void __launch_bounds__(128) k_idx_scores_tc(const float* __restrict__ iq, const float* __restrict__ iw, int ldw, float wscale,
                                                       const __half* __restrict__ ic, float* __restrict__ sc, int ld_sc, KvMap km, int nr, const uint4* packed = nullptr) {
    const int pos0 = km.pos0;
    constexpr int LDS = IDX_D + 8;
    __shared__ __align__(16) __half Ks[64][LDS];
    __shared__ __align__(16) __half Qs[PACK ? 1 : 64][LDS];
    __shared__ float ws[64];
    const int t0 = (OPT ? blockIdx.x : blockIdx.y) * 64, p0 = (OPT ? blockIdx.y : blockIdx.x) * 64;
    if (p0 > pos0 + t0 + 63) return;   // above the diagonal for every row of the tile
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (OPT) {
        const int nmax = pos0 + min(t0 + 64, nr);
        for (int i = tid; i < 64 * IDX_D / 16; i += 128) {
            const int r = i >> 3, c = (i & 7) * 16;
            const int p = p0 + r;
            uint4* dst = reinterpret_cast<uint4*>(&Ks[r][c]);
            if (p < nmax) {
                const size_t ph = km.phys(km.slot, p);
                if (km.bank.end || km.iq8) {
                    const int4 raw = __ldg(reinterpret_cast<const int4*>(km.idx(ph) + c));
                    const float d = __half2float(__ldg(km.scale(ph) + (c >> 5)));
                    const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
                    dst[0] = make_uint4(pack_h2(b[0]*d, b[1]*d), pack_h2(b[2]*d, b[3]*d), pack_h2(b[4]*d, b[5]*d), pack_h2(b[6]*d, b[7]*d));
                    dst[1] = make_uint4(pack_h2(b[8]*d, b[9]*d), pack_h2(b[10]*d, b[11]*d), pack_h2(b[12]*d, b[13]*d), pack_h2(b[14]*d, b[15]*d));
                } else {
                    const uint4* src = reinterpret_cast<const uint4*>(ic + ph * IDX_D + c);
                    dst[0] = __ldg(src); dst[1] = __ldg(src + 1);
                }
            } else {
                dst[0] = make_uint4(0, 0, 0, 0); dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
    } else {
        const int nmax = pos0 + min(t0 + 64, nr);
        for (int i = tid; i < 64 * IDX_D / 8; i += 128) {
            const int r = i >> 4, c = (i & 15) * 8;
            const int p = p0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (p < nmax) {
                const size_t ph = km.phys(km.slot, p);
                if (km.bank.end || km.iq8) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(km.idx(ph) + c);
                    const float d = __half2float(km.scale(ph)[(c >> 5)]);
                    const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
                    v = make_uint4(pack_h2(b[0] * d, b[1] * d), pack_h2(b[2] * d, b[3] * d), pack_h2(b[4] * d, b[5] * d), pack_h2(b[6] * d, b[7] * d));
                } else v = *reinterpret_cast<const uint4*>(ic + ph * IDX_D + c);
            }
            *reinterpret_cast<uint4*>(&Ks[r][c]) = v;
        }
    }
    float score[8][4];
#pragma unroll
    for (int a = 0; a < 8; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) score[a][b] = 0.f;
    if constexpr (PACK) __syncthreads();  // keys are shared by the four warps
    for (int h = 0; h < IDX_H; ++h) {
        if constexpr (!PACK) {
            __syncthreads();
            for (int i = tid; i < 64 * IDX_D / 8; i += 128) {
                const int r = i >> 4, c = (i & 15) * 8;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (t0 + r < nr) {
                    const float4* src = reinterpret_cast<const float4*>(iq + (size_t) (t0 + r) * IDX_H * IDX_D + h * IDX_D + c);
                    const float4 f0 = src[0], f1 = src[1];
                    v = make_uint4(pack_h2(f0.x, f0.y), pack_h2(f0.z, f0.w), pack_h2(f1.x, f1.y), pack_h2(f1.z, f1.w));
                }
                *reinterpret_cast<uint4*>(&Qs[r][c]) = v;
            }
            if (tid < 64) ws[tid] = t0 + tid < nr ? iw[(size_t) (t0 + tid) * ldw + h] * wscale : 0.f;
            __syncthreads();
        }
        float acc[8][4];
#pragma unroll
        for (int a = 0; a < 8; ++a)
#pragma unroll
            for (int b = 0; b < 4; ++b) acc[a][b] = 0.f;
#pragma unroll
        for (int kk = 0; kk < IDX_D / 16; ++kk) {
            uint32_t a[4];
            if constexpr (PACK) {
                const int group = t0 / 16 + warp;
                const uint4 v = group * 16 < nr ? packed[((group * IDX_H + h) * (IDX_D / 16) + kk) * 32 + lane]
                                                : make_uint4(0, 0, 0, 0);
                a[0] = v.x; a[1] = v.y; a[2] = v.z; a[3] = v.w;
            } else ldsm_x4(a, &Qs[warp * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t r[4];
                ldsm_x4(r, &Ks[np * 16 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                const uint32_t b0[2] = {r[0], r[1]}, b1[2] = {r[2], r[3]};
                mma_f16(acc[2 * np], a, b0);
                mma_f16(acc[2 * np + 1], a, b1);
            }
        }
        const int r = warp * 16 + (lane >> 2);
        const float w0 = PACK ? (t0+r < nr ? iw[(size_t)(t0+r)*ldw+h] * wscale : 0.f) : ws[r];
        const float w1 = PACK ? (t0+r+8 < nr ? iw[(size_t)(t0+r+8)*ldw+h] * wscale : 0.f) : ws[r+8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            score[nt][0] += fmaxf(acc[nt][0], 0.f) * w0;
            score[nt][1] += fmaxf(acc[nt][1], 0.f) * w0;
            score[nt][2] += fmaxf(acc[nt][2], 0.f) * w1;
            score[nt][3] += fmaxf(acc[nt][3], 0.f) * w1;
        }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int t = t0 + warp * 16 + (lane >> 2) + half * 8;
        if (t >= nr) continue;
        const int n = min(pos0 + t + 1, ld_sc);
        float* row = sc + (size_t) t * ld_sc;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int p = p0 + nt * 8 + (lane & 3) * 2;
            if (p < n) row[p] = score[nt][2 * half];
            if (p + 1 < n) row[p + 1] = score[nt][2 * half + 1];
        }
    }
}
// Grouped expert GEMM, one 128-row x 64-column tile of one expert per block (grid ntiles x N/64), 256 threads.
//   MODE 0 (up):   H[h0 + r][n] = bf16(relu2c(UP_e[n] . latent[t_r]))           K = 768,  N = 4096
//   MODE 1 (down): out[t_r][n] += wts[p_r] * (DOWN_e[n] . H[h0 + r])             K = 4096, N = 768
// Weights dequantized to bf16 in shared memory (MXFP4: exactly); activations bf16; fp32 accumulate.
// Precompute the exact same bfloat16 products as fp4_tab + e8m0_gpu.
// 4 KiB per GPU, indexed by the block exponent. Low and high bytes of
// magnitudes 0..7 are separate so PRMT can expand four codes at once.
__device__ uint4 fp4_bf[256];
__global__ void k_init_fp4_bf() {
    const unsigned e=threadIdx.x;
    uint4 b={};
    #pragma unroll
    for(int j=0;j<8;++j) {
        unsigned short x=__bfloat16_as_ushort(__float2bfloat16_rn(c_kv_fp4[j]*e8m0_gpu(e)));
        int sh=(j&3)*8;
        if(j<4) { b.x|=(x&255u)<<sh; b.z|=(x>>8u)<<sh; }
        else    { b.y|=(x&255u)<<sh; b.w|=(x>>8u)<<sh; }
    }
    fp4_bf[e]=b;
}
template <bool ZERO = true>   // ZERO: code 8 is a zero (MXFP4)
__device__ __forceinline__ uint2 expand4(uint4 b,unsigned codes) {
    unsigned lo=__byte_perm(b.x,b.y,codes);
    unsigned hp=__byte_perm(b.z,b.w,codes);
    // A signed zero code still represents positive zero.
    unsigned hn=__byte_perm(b.z^(ZERO ? 0x80808000u : 0x80808080u),b.w^0x80808080u,codes);
    unsigned hi=__byte_perm(hp,hn,0x3210u | ((codes&0x8888u)>>1));
    return make_uint2(__byte_perm(lo,hi,0x6240),__byte_perm(lo,hi,0x7351));
}
__global__ void k_test_fp4_bf(int* errors) {
    unsigned e=blockIdx.x;
    unsigned code=threadIdx.x + (blockIdx.y<<8);
    uint2 r=expand4(fp4_bf[e],code);
    #pragma unroll
    for(int j=0;j<4;++j) {
        float x=c_kv_fp4[(code>>(j*4))&15]*e8m0_gpu(e);
        unsigned value=((j&1 ? r.y:r.x)>>(16*(j>>1)))&65535;
        if (value!=__bfloat16_as_ushort(__float2bfloat16_rn(x))) atomicAdd(errors,1);
    }
}

template <int F> __device__ __forceinline__ float level_f(int i) { return (float) (int8_t) ((i < 4 ? FmtK<F>::t0 : FmtK<F>::t1) >> (8 * (i & 3))); }
// 8 values as the split bf16 table expand4 reads
__device__ __forceinline__ uint4 bf_table(const float (&v)[8]) {
    uint32_t x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = pack_bf2(v[2 * i], v[2 * i + 1]);
    return make_uint4(__byte_perm(x[0], x[1], 0x6420), __byte_perm(x[2], x[3], 0x6420), __byte_perm(x[0], x[1], 0x7531), __byte_perm(x[2], x[3], 0x7531));
}
// one 32-value block as bf16 pairs: lo[8] = values 0..15, hi[8] = values 16..31
template <int F> __device__ __forceinline__ void xb_bf16(const uint8_t* h, size_t b, uint32_t (&lo)[8], uint32_t (&hi)[8]) {
    XBlock<F> o; xb_load<F>(h, b, o);
    const unsigned w[4] = {o.q.x, o.q.y, o.q.z, o.q.w};
    if constexpr (F == EF_MXFP4 || F == EF_IQ3XXS || F == EF_IQ3S) {
        uint4 lut;
        if constexpr (F == EF_MXFP4) lut = fp4_bf[o.e];
        else {
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = level_f<F>(i) * o.s0;
            lut = bf_table(v);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 a = expand4<F == EF_MXFP4>(lut, w[k]), c = expand4<F == EF_MXFP4>(lut, w[k] >> 16);
            lo[2 * k] = a.x; hi[2 * k] = a.y; lo[2 * k + 1] = c.x; hi[2 * k + 1] = c.y;
        }
    } else {   // the two halves of the block have their own scales
        float v0[8], v1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float l = level_f<F>(i); v0[i] = l * o.s0 - o.m0; v1[i] = l * o.s1 - o.m1; }
        const uint4 l0 = bf_table(v0), l1 = bf_table(v1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[2 * k] = expand4<false>(l0, w[k]).x; hi[2 * k] = expand4<false>(l1, w[k]).y;
            lo[2 * k + 1] = expand4<false>(l0, w[k] >> 16).x; hi[2 * k + 1] = expand4<false>(l1, w[k] >> 16).y;
        }
    }
}
// every block of a half through the kernels' two decoders, against reference floats: errors[0] = largest |bf16 - ref| / |ref|max
// of the block beyond rounding, errors[1] = wrong int8-path values (tests only)
template <int F> __global__ void k_test_half(const uint8_t* h, const float* ref, int* bad) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (size_t) HALF_BLK) return;
    uint32_t lo[8], hi[8]; xb_bf16<F>(h, b, lo, hi);
    XBlock<F> o; xb_load<F>(h, b, o);
    int n = 0; float mx = 0.f;
    for (int j = 0; j < 32; ++j) mx = fmaxf(mx, fabsf(ref[b * 32 + j]));
    for (int j = 0; j < 32; ++j) {
        const uint32_t p = j < 16 ? lo[j >> 1] : hi[(j - 16) >> 1];
        const float r = ref[b * 32 + j], v = bf2f((j & 1) ? p >> 16 : p & 0xFFFFu);
        if (v != bf2f(pack_bf2(r, 0.f) & 0xFFFFu) && fabsf(v - r) > 0.0040f * mx) ++n;
        int xi[8] = {0, 0, 0, 0, 0, 0, 0, 0}; xi[j >> 2] = 1 << (8 * (j & 3));
        if (fabsf(xb_dot_i8<F>(o, xi) - r) > 1e-6f * mx) ++n;
    }
    if (n) atomicAdd(bad, n);
}

template <int MODE, int F, bool MX4C = false>
__global__ void __launch_bounds__(256) k_moe_gemm(const MoeTile* __restrict__ tiles, const int* __restrict__ plist,
                                                  const float* __restrict__ latent, const float* __restrict__ wts,
                                                  __nv_bfloat16* __restrict__ H, float* __restrict__ out, int ldo, size_t dn_off) {
    constexpr int BM = 128, BN = 64, BK = 64, LDS = BK + 8;
    constexpr int K = MODE == 0 ? LATENT : FF_EXP;
    constexpr int NBK = K / 32;
    __shared__ __align__(16) __nv_bfloat16 As[BM][LDS];
    __shared__ __align__(16) __nv_bfloat16 Bs[BN][LDS];
    __shared__ int pk[BM];
    const MoeTile tl = tiles[blockIdx.y];
    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    if (tid < BM) pk[tid] = tid < tl.rows ? plist[tl.p0 + tid] : -1;
    __syncthreads();
    const uint8_t* wh = tl.w + (MODE == 0 ? (size_t) 0 : dn_off);
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        {   // A: row r = tid / 2, 32 values at hh * 32
            const int r = tid >> 1, hh = tid & 1;
            uint4* dst = reinterpret_cast<uint4*>(&As[r][hh * 32]);
            if (MODE == 0) {
                const int p = pk[r];
                if (p >= 0) {
                    const float4* src = reinterpret_cast<const float4*>(latent + (size_t) (p / N_USED) * LATENT + k0 + hh * 32);
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const float4 f0 = src[2 * v], f1 = src[2 * v + 1];
                        dst[v] = make_uint4(pack_bf2(f0.x, f0.y), pack_bf2(f0.z, f0.w), pack_bf2(f1.x, f1.y), pack_bf2(f1.z, f1.w));
                    }
                } else {
#pragma unroll
                    for (int v = 0; v < 4; ++v) dst[v] = make_uint4(0, 0, 0, 0);
                }
            } else {
                if (r < tl.rows) {
                    const uint4* src = reinterpret_cast<const uint4*>(H + (size_t) (tl.h0 + r) * FF_EXP + k0 + hh * 32);
#pragma unroll
                    for (int v = 0; v < 4; ++v) dst[v] = src[v];
                } else {
#pragma unroll
                    for (int v = 0; v < 4; ++v) dst[v] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        if constexpr (MODE == 1 && F == EF_MXFP4 && MX4C) {
            // MX4C-256 fallback loader for BF16 Tensor Core path (BN=64, BK=64)
            const int rt = n0 >> 8, r_off = n0 & 255;   // r_off in {0, 64, 128, 192}
            const int kb0 = k0 >> 5;
            const int w = tid & 7;                      // 8 uint32_t words = 32 bytes = 64 rows (r_off + 8*w .. +7)
            const int g = tid >> 3;                     // 32 groups of 2 consecutive k-cols across BK=64
            const int kb = g >> 4, j0 = (g & 15) * 2;
            const size_t tile = (size_t) (kb0 + kb) * 3 + rt;
            const uint8_t* tp = wh + tile * (32 * 128) + (r_off >> 1);
            const uint2 sc8 = __ldg(reinterpret_cast<const uint2*>(wh + MX_SC + tile * 256 + r_off) + w);
            const float s0 = e8m0_gpu(sc8.x & 0xFFu), s1 = e8m0_gpu((sc8.x >> 8) & 0xFFu);
            const float s2 = e8m0_gpu((sc8.x >> 16) & 0xFFu), s3 = e8m0_gpu(sc8.x >> 24);
            const float s4 = e8m0_gpu(sc8.y & 0xFFu), s5 = e8m0_gpu((sc8.y >> 8) & 0xFFu);
            const float s6 = e8m0_gpu((sc8.y >> 16) & 0xFFu), s7 = e8m0_gpu(sc8.y >> 24);
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(tp + (j0 + 0) * 128) + w);
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(tp + (j0 + 1) * 128) + w);
            const int2 v0 = fp4_tab((int) q0), v1 = fp4_tab((int) q1);
            const int k_loc = g * 2;
            *reinterpret_cast<uint32_t*>(&Bs[8 * w + 0][k_loc]) = pack_bf2((float)(int8_t)(v0.x) * s0,       (float)(int8_t)(v1.x) * s0);
            *reinterpret_cast<uint32_t*>(&Bs[8 * w + 1][k_loc]) = pack_bf2((float)(int8_t)(v0.y) * s1,       (float)(int8_t)(v1.y) * s1);
            *reinterpret_cast<uint32_t*>(&Bs[8 * w + 2][k_loc]) = pack_bf2((float)(int8_t)(v0.x >> 8) * s2,  (float)(int8_t)(v1.x >> 8) * s2);
            *reinterpret_cast<uint32_t*>(&Bs[8 * w + 3][k_loc]) = pack_bf2((float)(int8_t)(v0.y >> 8) * s3,  (float)(int8_t)(v1.y >> 8) * s3);
            *reinterpret_cast<uint32_t*>(&Bs[8 * w + 4][k_loc]) = pack_bf2((float)(int8_t)(v0.x >> 16) * s4, (float)(int8_t)(v1.x >> 16) * s4);
            *reinterpret_cast<uint32_t*>(&Bs[8 * w + 5][k_loc]) = pack_bf2((float)(int8_t)(v0.y >> 16) * s5, (float)(int8_t)(v1.y >> 16) * s5);
            *reinterpret_cast<uint32_t*>(&Bs[8 * w + 6][k_loc]) = pack_bf2((float)(int8_t)(v0.x >> 24) * s6, (float)(int8_t)(v1.x >> 24) * s6);
            *reinterpret_cast<uint32_t*>(&Bs[8 * w + 7][k_loc]) = pack_bf2((float)(int8_t)(v0.y >> 24) * s7, (float)(int8_t)(v1.y >> 24) * s7);
        } else if (tid < 2 * BN) {   // B: weight row n0 + tid / 2, block k0 / 32 + (tid & 1) -> 32 bf16
            const int rr = tid >> 1, kb = (k0 >> 5) + (tid & 1);
            uint32_t lo[8], hi[8];
            xb_bf16<F>(wh, (size_t) (n0 + rr) * NBK + kb, lo, hi);
            uint4* dst = reinterpret_cast<uint4*>(&Bs[rr][(tid & 1) * 32]);
            dst[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
            dst[1] = make_uint4(lo[4], lo[5], lo[6], lo[7]);
            dst[2] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            dst[3] = make_uint4(hi[4], hi[5], hi[6], hi[7]);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) ldsm_x4(a[mt], &As[wm * 32 + mt * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t r[4];
                ldsm_x4(r, &Bs[wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                b[2 * np][0] = r[0]; b[2 * np][1] = r[1]; b[2 * np + 1][0] = r[2]; b[2 * np + 1][1] = r[3];
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) mma_bf16(acc[mt][nt], a[mt], b[nt]);
        }
        __syncthreads();
    }
    const int g = lane >> 2, c4 = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int r = wm * 32 + mt * 16 + g + hr * 8;
            if (r >= tl.rows) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = n0 + wn * 32 + nt * 8 + 2 * c4;
                const float v0 = acc[mt][nt][2 * hr], v1 = acc[mt][nt][2 * hr + 1];
                if (MODE == 0) {
                    *reinterpret_cast<uint32_t*>(H + (size_t) (tl.h0 + r) * FF_EXP + col) = pack_bf2(relu2c(v0), relu2c(v1));
                } else {
                    const int p = pk[r];
                    const float wk = wts[p];
                    float* o = out + (size_t) (p / N_USED) * ldo + col;
                    atomicAdd(o, wk * v0);
                    atomicAdd(o + 1, wk * v1);
                }
            }
        }
}

// MXFP4 experts only. Fast sm_86 INT8 Tensor Core grouped MoE GEMM (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 + cp.async double-buf!).
// Eliminates BF16 LUT expansion, cuts Tensor Core instructions 2x, halves H scratch traffic, LDS-free epilogue quant!
//   MODE 0 (up):   Hq/Hd[h0+r] = q8(relu2c(UP_e . Aq[p_r/N_USED]))    K = 768,  N = 4096
//   MODE 1 (down): out[p_r/N_USED] += wts[p_r] * (DOWN_e . Hq[h0+r])  K = 4096, N = 768
template <int MODE, bool PIPE = false, bool MX4C = false>
__global__ void __launch_bounds__(256) k_moe_gemm_s8(const MoeTile* __restrict__ tiles, const int* __restrict__ plist,
                                                     const int8_t* __restrict__ Aq, const float* __restrict__ Ad,
                                                     const float* __restrict__ wts,
                                                     int8_t* __restrict__ Hq, float* __restrict__ Hd,
                                                     float* __restrict__ out, int ldo, size_t dn_off) {
    constexpr int BM = 64, BN = 128, BK = 64, APAD = 16;
    constexpr int K = MODE == 0 ? LATENT : FF_EXP;
    constexpr int NBK = K / 32;
    __shared__ __align__(16) int8_t As[2][BM][BK + APAD];
    __shared__ float Ads[2][BM][2];
    __shared__ __align__(16) int8_t Bs[2][BN][BK + APAD];
    __shared__ float Bds[2][BN][2];
    __shared__ int pk[BM];

    const MoeTile tl = tiles[blockIdx.y];
    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, c = lane & 3;
    if (tid < BM) pk[tid] = tid < tl.rows ? plist[tl.p0 + tid] : -1;
    __syncthreads();

    const uint8_t* wh = tl.w + (MODE == 0 ? 0 : dn_off);   // the MXFP4 half: codes at 0, block scales at MX_SC
    const uint4* wq = reinterpret_cast<const uint4*>(wh);
    const uint8_t* wsc = wh + MX_SC;
    const int8_t* srcA = Aq;
    const float* srcAd = Ad;

    auto issue_a = [&](int s, int k0) {
        const int kb0 = k0 >> 5;
        const int r = tid >> 2, q = tid & 3;
        const bool ok = MODE == 0 ? (pk[r] >= 0) : (r < tl.rows);
        const int row = MODE == 0 ? (ok ? pk[r] / N_USED : 0) : (ok ? tl.h0 + r : 0);
        cp_async_16(&As[s][r][q * 16], srcA + (size_t) row * K + k0 + q * 16, ok);
        if (!(q & 1)) Ads[s][r][q >> 1] = ok ? __ldg(srcAd + (size_t) row * NBK + kb0 + (q >> 1)) : 0.f;
        cp_async_commit();
    };
    const int br = tid >> 1, bb = tid & 1;
    // MX4C-256 zero-bank-conflict loader: 8 warps = [kb=0..1][w_half=0..1][k_half=0..1],
    // inside each warp: sub_w = lane & 7 (8 uint32 = 32B coalesced sector), sub_g = lane >> 3 (4 x 4 cols = 16B).
    const int mx_rt = blockIdx.x >> 1, mx_hr = blockIdx.x & 1;
    const int mx_kb = warp >> 2, mx_wh = (warp >> 1) & 1, mx_kh = warp & 1;
    const int mx_sw = lane & 7, mx_sg = lane >> 3;
    const int mx_w = mx_wh * 8 + mx_sw;
    const int mx_j0 = mx_kh * 16 + mx_sg * 4;
    const int mx_k16 = mx_kb * 32 + mx_kh * 16;
    auto prefetch_b = [&](int k0, uint4& qr, uint8_t& er, uint8_t& er1) {
        if constexpr (MODE == 1 && MX4C) {
            const int kb0 = k0 >> 5;
            const size_t tile = (size_t) (kb0 + mx_kb) * 3 + mx_rt;
            const uint8_t* tp = wh + tile * (32 * 128) + mx_hr * 64;
            qr.x = __ldcs(reinterpret_cast<const uint32_t*>(tp + (mx_j0 + 0) * 128) + mx_w);
            qr.y = __ldcs(reinterpret_cast<const uint32_t*>(tp + (mx_j0 + 1) * 128) + mx_w);
            qr.z = __ldcs(reinterpret_cast<const uint32_t*>(tp + (mx_j0 + 2) * 128) + mx_w);
            qr.w = __ldcs(reinterpret_cast<const uint32_t*>(tp + (mx_j0 + 3) * 128) + mx_w);
            if (tid < 128) {
                er  = __ldcs(wsc + ((size_t) kb0 * 3 + mx_rt) * 256 + mx_hr * 128 + tid);
                er1 = __ldcs(wsc + ((size_t) (kb0 + 1) * 3 + mx_rt) * 256 + mx_hr * 128 + tid);
            }
        } else {
            const size_t wi = (size_t) (n0 + br) * NBK + (k0 >> 5) + bb;
            qr = __ldcs(wq + wi);
            er = __ldcs(wsc + wi);
        }
    };
    auto unpack_b = [&](int s, uint4 q, uint8_t e, uint8_t e1) {
        if constexpr (MODE == 1 && MX4C) {
            const int2 v0 = fp4_tab((int) q.x), v1 = fp4_tab((int) q.y);
            const int2 v2 = fp4_tab((int) q.z), v3 = fp4_tab((int) q.w);
            auto xpose4 = [](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t (&r)[4]) {
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                r[0] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                r[1] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                r[2] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                r[3] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            };
            uint32_t re[4], ro[4];
            xpose4((uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v2.x, (uint32_t) v3.x, re);
            xpose4((uint32_t) v0.y, (uint32_t) v1.y, (uint32_t) v2.y, (uint32_t) v3.y, ro);
            // 4-lane warp shuffle: lane (mx_sg, mx_sw) gathers 4 consecutive uint32_t (= 16B int4) for rows 8*mx_w + 2*mx_sg and +1
            const uint32_t my_e = (mx_sg == 0) ? re[0] : (mx_sg == 1 ? re[1] : (mx_sg == 2 ? re[2] : re[3]));
            const uint32_t my_o = (mx_sg == 0) ? ro[0] : (mx_sg == 1 ? ro[1] : (mx_sg == 2 ? ro[2] : ro[3]));
            (void) my_e; (void) my_o;
            uint32_t ge[4], go[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int src_l = mx_sw + k * 8;
                const uint32_t e0 = __shfl_sync(0xffffffffu, re[0], src_l);
                const uint32_t e1_ = __shfl_sync(0xffffffffu, re[1], src_l);
                const uint32_t e2 = __shfl_sync(0xffffffffu, re[2], src_l);
                const uint32_t e3 = __shfl_sync(0xffffffffu, re[3], src_l);
                ge[k] = (mx_sg == 0) ? e0 : (mx_sg == 1 ? e1_ : (mx_sg == 2 ? e2 : e3));
                const uint32_t o0 = __shfl_sync(0xffffffffu, ro[0], src_l);
                const uint32_t o1 = __shfl_sync(0xffffffffu, ro[1], src_l);
                const uint32_t o2 = __shfl_sync(0xffffffffu, ro[2], src_l);
                const uint32_t o3 = __shfl_sync(0xffffffffu, ro[3], src_l);
                go[k] = (mx_sg == 0) ? o0 : (mx_sg == 1 ? o1 : (mx_sg == 2 ? o2 : o3));
            }
            const int rowA = 8 * mx_w + 2 * mx_sg;
            const int col_swiz = (((mx_k16 >> 4) ^ ((rowA >> 3) & 3)) << 4);
            *reinterpret_cast<uint4*>(&Bs[s][rowA + 0][col_swiz]) = make_uint4(ge[0], ge[1], ge[2], ge[3]);
            *reinterpret_cast<uint4*>(&Bs[s][rowA + 1][col_swiz]) = make_uint4(go[0], go[1], go[2], go[3]);
            if (tid < 128) {
                Bds[s][tid][0] = e8m0_gpu(e);
                Bds[s][tid][1] = e8m0_gpu(e1);
            }
        } else {
            const int2 v0 = fp4_tab((int) q.x), v1 = fp4_tab((int) q.y);
            const int2 v2 = fp4_tab((int) q.z), v3 = fp4_tab((int) q.w);
            int4* dst = reinterpret_cast<int4*>(&Bs[s][br][bb * 32]);
            dst[0] = make_int4(v0.x, v1.x, v2.x, v3.x);
            dst[1] = make_int4(v0.y, v1.y, v2.y, v3.y);
            Bds[s][br][bb] = e8m0_gpu(e);
        }
    };
    auto issue_stage = [&](int s, int k0) {
        issue_a(s, k0);
        uint4 qr; uint8_t er = 0, er1 = 0;
        prefetch_b(k0, qr, er, er1);
        unpack_b(s, qr, er, er1);
    };

    float acc[2][4][4] = {};
    constexpr int NST = K / BK;
    uint4 qn; uint8_t en = 0, en1 = 0;
    if constexpr (PIPE) {
        issue_a(0, 0);
        prefetch_b(0, qn, en, en1);
        unpack_b(0, qn, en, en1);
    } else {
        issue_stage(0, 0);
    }
    cp_async_wait<0>();
    __syncthreads();
    for (int st = 0; st < NST; ++st) {
        const int cur = st & 1, nxt = cur ^ 1;
        if (st + 1 < NST) {
            if constexpr (PIPE) { issue_a(nxt, (st + 1) * BK); prefetch_b((st + 1) * BK, qn, en, en1); }
            else issue_stage(nxt, (st + 1) * BK);
        }
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const int ko = kb * 32;
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                ldsm_x4(a[mt], &As[cur][wm * 32 + mt * 16 + (lane & 15)][ko + (lane >> 4) * 16]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t rr[4];
                const int br_l = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc_l = (MODE == 1 && MX4C)
                    ? ((((ko >> 4) + ((lane >> 3) & 1)) ^ ((br_l >> 3) & 3)) << 4)
                    : (ko + ((lane >> 3) & 1) * 16);
                ldsm_x4(rr, &Bs[cur][br_l][bc_l]);
                b[2 * np][0] = rr[0]; b[2 * np][1] = rr[1]; b[2 * np + 1][0] = rr[2]; b[2 * np + 1][1] = rr[3];
            }
            const float ad0[2] = {Ads[cur][wm * 32 + g][kb], Ads[cur][wm * 32 + 16 + g][kb]};
            const float ad1[2] = {Ads[cur][wm * 32 + g + 8][kb], Ads[cur][wm * 32 + 24 + g][kb]};
            float bd0[4], bd1[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                bd0[nt] = Bds[cur][wn * 32 + nt * 8 + 2 * c][kb];
                bd1[nt] = Bds[cur][wn * 32 + nt * 8 + 2 * c + 1][kb];
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int id[4] = {0, 0, 0, 0};
                    mma_s8_16832(id, a[mt], b[nt]);
                    acc[mt][nt][0] += (float) id[0] * (ad0[mt] * bd0[nt]);
                    acc[mt][nt][1] += (float) id[1] * (ad0[mt] * bd1[nt]);
                    acc[mt][nt][2] += (float) id[2] * (ad1[mt] * bd0[nt]);
                    acc[mt][nt][3] += (float) id[3] * (ad1[mt] * bd1[nt]);
                }
            }
        }
        if (st + 1 < NST) {
            if constexpr (PIPE) unpack_b(nxt, qn, en, en1);
            cp_async_wait<0>();
        }
        __syncthreads();
    }
    if constexpr (MODE == 0) {
        const int blk32 = (n0 + wn * 32) >> 5;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int r = wm * 32 + mt * 16 + g + hr * 8;
                if (r >= tl.rows) continue;
                float v[8], m = 0.f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    v[2 * nt]     = relu2c(acc[mt][nt][2 * hr]);
                    v[2 * nt + 1] = relu2c(acc[mt][nt][2 * hr + 1]);
                    m = fmaxf(m, fmaxf(v[2 * nt], v[2 * nt + 1]));
                }
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                const float inv = m > 0.f ? 127.f / m : 0.f;
                const size_t ro = (size_t) (tl.h0 + r) * FF_EXP + blk32 * 32;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint16_t pk2 = (uint16_t) ((uint8_t) __float2int_rn(v[2 * nt] * inv))
                                       | ((uint16_t) ((uint8_t) __float2int_rn(v[2 * nt + 1] * inv)) << 8);
                    *reinterpret_cast<uint16_t*>(Hq + ro + nt * 8 + 2 * c) = pk2;
                }
                if (c == 0) Hd[(size_t) (tl.h0 + r) * (FF_EXP / 32) + blk32] = m * (1.f / 127.f);
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int r = wm * 32 + mt * 16 + g + hr * 8;
                if (r >= tl.rows) continue;
                const int p = pk[r];
                const float wk = wts[p];
                float* o = out + (size_t) (p / N_USED) * ldo + n0 + wn * 32;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    atomicAdd(o + nt * 8 + 2 * c,     wk * acc[mt][nt][2 * hr]);
                    atomicAdd(o + nt * 8 + 2 * c + 1, wk * acc[mt][nt][2 * hr + 1]);
                }
            }
        }
    }
}

// small tables between host-mapped memory and the card through the SMs, not the copy engines (whose H2D queue is full
// of expert uploads during a prompt)
__global__ void k_copy_words(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
    __threadfence_system();
}
__global__ void k_copy_words_v(const uint32_t* __restrict__ src, volatile uint32_t* dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
    __threadfence_system();
}

// ------------------------------------------------------------------------------------------------------------ exchange
// prompt-sized put: many blocks copy own rows into the host slot; the flag goes up in a separate launch after it
__global__ void k_x_put_pf(float* __restrict__ dst, const float* __restrict__ src, int ld, int W, int T) {
    const int W4 = W / 4;
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) W4 * T; i += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / W4), c = (int) (i - (size_t) t * W4) * 4;
        d4[i] = *reinterpret_cast<const float4*>(src + (size_t) t * ld + c);
    }
    __threadfence_system();
}
__global__ void k_x_flag(volatile uint32_t* flag, uint32_t epoch) {
    __threadfence_system();
    *flag = epoch;
}
__global__ void k_x_flag_dev(uint32_t* flag, uint32_t epoch) {
    __threadfence();
    atomicExch(flag, epoch);
}
__global__ void k_x_wait_dev(uint32_t* flag, uint32_t epoch) {
    while (atomicAdd(flag, 0u) != epoch) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(256);
#endif
    }
    __threadfence();
}

// Prompt all-reduce, fp16 on the wire, as a reduce-scatter + all-gather over column slices:
//   put:    own fp32 partial -> fp16 P[self] [T][W] in host memory, then flag f1
//   reduce: (slice owner) wait for every other card's f1; sum = own fp32 + others' fp16 over its columns [c0, c1);
//           r = fp16(sum) into the host SUM [T][W] and float(r) into dst; then flag f2
//   gather: wait for the other owners' f2; dst = SUM over the columns outside [c0, c1)
// every card ends with the same bits.  W, c0, c1 % 8 == 0; ld, ldd % 4 == 0.
struct XchgH {
    __half* P;                 // [MAX_CARDS][cap] (this slot)
    __half* SUM;               // [cap]
    volatile uint32_t* f1;     // [MAX_CARDS] (this slot)
    volatile uint32_t* f2;     // [MAX_CARDS]
};
__global__ void k_xp_put(__half* __restrict__ dst, const float* __restrict__ src, int ld, int W, int T) {
    const int W8 = W / 8;
    uint4* d = reinterpret_cast<uint4*>(dst);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) W8 * T; i += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / W8), c = (int) (i - (size_t) t * W8) * 8;
        const float4 a = *reinterpret_cast<const float4*>(src + (size_t) t * ld + c);
        const float4 b = *reinterpret_cast<const float4*>(src + (size_t) t * ld + c + 4);
        d[i] = make_uint4(pack_h2(a.x, a.y), pack_h2(a.z, a.w), pack_h2(b.x, b.y), pack_h2(b.z, b.w));
    }
    __threadfence_system();
}
__device__ __forceinline__ void h8_to_f(const uint4 v, float (&f)[8]) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) { const float2 x = __half22float2(h[k]); f[2 * k] = x.x; f[2 * k + 1] = x.y; }
}
__global__ void k_xp_reduce(XchgH x, size_t cap, int G, int self, const float* __restrict__ src, int ld, float* __restrict__ dst,
                            int ldd, int W, int T, int c0, int c1, uint32_t epoch) {
    const int g = threadIdx.x;
    if (g < G && g != self) { while (x.f1[g] != epoch) { } __threadfence_system(); }
    __syncthreads();
    const int S8 = (c1 - c0) / 8;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) S8 * T; i += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / S8), c = c0 + (int) (i - (size_t) t * S8) * 8;
        const size_t hi = ((size_t) t * W + c) / 8;   // uint4 index in a [T][W] half buffer
        uint4 v[MAX_CARDS];
#pragma unroll
        for (int p = 0; p < MAX_CARDS; ++p)
            if (p < G && p != self) v[p] = __ldcv(reinterpret_cast<const uint4*>(x.P + (size_t) p * cap) + hi);
        float s[8];
        const float4 a = *reinterpret_cast<const float4*>(src + (size_t) t * ld + c);
        const float4 b = *reinterpret_cast<const float4*>(src + (size_t) t * ld + c + 4);
        s[0] = a.x; s[1] = a.y; s[2] = a.z; s[3] = a.w; s[4] = b.x; s[5] = b.y; s[6] = b.z; s[7] = b.w;
#pragma unroll
        for (int p = 0; p < MAX_CARDS; ++p)
            if (p < G && p != self) {
                float f[8]; h8_to_f(v[p], f);
#pragma unroll
                for (int k = 0; k < 8; ++k) s[k] += f[k];
            }
        const uint4 r = make_uint4(pack_h2(s[0], s[1]), pack_h2(s[2], s[3]), pack_h2(s[4], s[5]), pack_h2(s[6], s[7]));
        reinterpret_cast<uint4*>(x.SUM)[hi] = r;
        float f[8]; h8_to_f(r, f);
        float* d = dst + (size_t) t * ldd + c;
        *reinterpret_cast<float4*>(d) = make_float4(f[0], f[1], f[2], f[3]);
        *reinterpret_cast<float4*>(d + 4) = make_float4(f[4], f[5], f[6], f[7]);
    }
    __threadfence_system();
}
// owners: bit g set = card g owns a nonempty slice
__global__ void k_xp_gather(XchgH x, int G, int self, unsigned owners, float* __restrict__ dst, int ldd, int W, int T, int c0, int c1,
                            uint32_t epoch) {
    const int g = threadIdx.x;
    if (g < G && g != self && ((owners >> g) & 1u)) { while (x.f2[g] != epoch) { } __threadfence_system(); }
    __syncthreads();
    const int W8 = W / 8, k0 = c0 / 8, k1 = c1 / 8, O8 = W8 - (k1 - k0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) O8 * T; i += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / O8);
        int k = (int) (i - (size_t) t * O8);
        if (k >= k0) k += k1 - k0;
        const uint4 r = __ldcv(reinterpret_cast<const uint4*>(x.SUM) + (size_t) t * W8 + k);
        float f[8]; h8_to_f(r, f);
        float* d = dst + (size_t) t * ldd + k * 8;
        *reinterpret_cast<float4*>(d) = make_float4(f[0], f[1], f[2], f[3]);
        *reinterpret_cast<float4*>(d + 4) = make_float4(f[4], f[5], f[6], f[7]);
    }
}

// The pipelined exchange: the host sums the cards' partials block by block (rows), so each card only writes its partial
// and reads the sum, both directions of its link at once.  CTAs [0, NP) put row blocks in order (per CTAs a block; the
// last one in raises the block's flag), CTAs [NP, grid) take each block's sum as soon as the host flags it.
struct XPipe {
    __half* P;                       // this card's partial [T][W]
    const __half* SUM;               // [T][W]
    volatile uint32_t* putf;         // this card's block flags
    const volatile uint32_t* sumf;   // the host's block flags
    unsigned* cnt;                   // [nblk] arrivals (device, back to 0 after each block)
};
__global__ void __launch_bounds__(256, 4) k_xp_pipe(XPipe x, const float* __restrict__ src, int ld, float* __restrict__ dst, int ldd, int W,
                                                    int T, int rows_blk, int nblk, int NP, uint32_t epoch) {
    const int W8 = W / 8;
    const uint32_t inv_W8 = (uint32_t) ((1ULL << 32) / (uint32_t) W8);
    if ((int) blockIdx.x < NP) {   // all put CTAs walk the blocks in order, so block 0 is out first
        for (int blk = 0; blk < nblk; ++blk) {
            const int r0 = blk * rows_blk, r1 = min(T, r0 + rows_blk);
            const int total = (r1 - r0) * W8;
            uint4* d = reinterpret_cast<uint4*>(x.P) + (size_t) r0 * W8;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += NP * blockDim.x) {
                int t_rel = (int) (((uint64_t) (unsigned) i * inv_W8) >> 32);
                if ((t_rel + 1) * W8 <= i) ++t_rel;
                const int c8 = i - t_rel * W8;
                const float* sr = src + (size_t) (r0 + t_rel) * ld + c8 * 8;
                const float4 a = *reinterpret_cast<const float4*>(sr);
                const float4 b = *reinterpret_cast<const float4*>(sr + 4);
                d[i] = make_uint4(pack_h2(a.x, a.y), pack_h2(a.z, a.w), pack_h2(b.x, b.y), pack_h2(b.z, b.w));
            }
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0 && atomicAdd(&x.cnt[blk], 1u) == (unsigned) (NP - 1)) {
                x.cnt[blk] = 0;
                __threadfence_system();
                x.putf[blk] = epoch;
            }
        }
        return;
    }
    const int j = blockIdx.x - NP, NG = gridDim.x - NP;
    for (int blk = 0; blk < nblk; ++blk) {
        if (threadIdx.x == 0) { while (x.sumf[blk] != epoch) { } __threadfence_system(); }
        __syncthreads();
        const int r0 = blk * rows_blk, r1 = min(T, r0 + rows_blk);
        const int total = (r1 - r0) * W8;
        const uint4* sr = reinterpret_cast<const uint4*>(x.SUM) + (size_t) r0 * W8;
        for (int i = j * blockDim.x + threadIdx.x; i < total; i += NG * blockDim.x) {
            int t_rel = (int) (((uint64_t) (unsigned) i * inv_W8) >> 32);
            if ((t_rel + 1) * W8 <= i) ++t_rel;
            const int c8 = i - t_rel * W8;
            const uint4 r = __ldcv(sr + i);
            float f[8]; h8_to_f(r, f);
            float* o = dst + (size_t) (r0 + t_rel) * ldd + c8 * 8;
            *reinterpret_cast<float4*>(o) = make_float4(f[0], f[1], f[2], f[3]);
            *reinterpret_cast<float4*>(o + 4) = make_float4(f[4], f[5], f[6], f[7]);
        }
        __syncthreads();
    }
}

// Q8_0 pipelined prompt exchange v2: 256-float chunks = [256 B int8 q | 16 B (8 x fp16) scales] = 272 B (100% 16B aligned PCIe bursts!).
struct XPipeQ8 {
    uint8_t* P;
    const uint8_t* SUM;
    volatile uint32_t* putf;
    const volatile uint32_t* sumf;
    unsigned* cnt;
};
__global__ void __launch_bounds__(256, 4) k_xp_pipe_q8(XPipeQ8 x, const float* __restrict__ src, int ld, float* __restrict__ dst, int ldd,
                                                       int W, int row_bytes, int T, int rows_blk, int nblk, int NP, uint32_t epoch) {
    const int NC = W >> 8;   // chunks of 256 floats
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if ((int) blockIdx.x < NP) {
        __shared__ __align__(16) int8_t qs[8][32];
        __shared__ __align__(16) __half ds[8];
        for (int blk = 0; blk < nblk; ++blk) {
            const int r0 = blk * rows_blk, r1 = min(T, r0 + rows_blk);
            const int total = (r1 - r0) * NC;
            for (int ci = blockIdx.x; ci < total; ci += NP) {
                const int t_rel = ci / NC, c = ci - t_rel * NC;
                const float v = src[(size_t) (r0 + t_rel) * ld + (c << 8) + tid];
                const float am = warp_max(fabsf(v));
                qs[warp][lane] = am > 0.f ? (int8_t) __float2int_rn(v * (127.f / am)) : (int8_t) 0;
                if (!lane) ds[warp] = __float2half(am * (1.f / 127.f));
                __syncthreads();
                uint4* out_u4 = reinterpret_cast<uint4*>(x.P + (size_t) (r0 + t_rel) * row_bytes + (size_t) c * 272);
                if (tid < 16) out_u4[tid] = reinterpret_cast<const uint4*>(qs)[tid];
                else if (tid == 16) out_u4[16] = *reinterpret_cast<const uint4*>(ds);
                __syncthreads();
            }
            __threadfence_system();
            __syncthreads();
            if (tid == 0 && atomicAdd(&x.cnt[blk], 1u) == (unsigned) (NP - 1)) {
                x.cnt[blk] = 0;
                __threadfence_system();
                x.putf[blk] = epoch;
            }
        }
        return;
    }
    const int j = blockIdx.x - NP, NG = gridDim.x - NP;
    __shared__ __align__(16) int8_t rq[256];
    __shared__ __align__(16) __half rd[8];
    for (int blk = 0; blk < nblk; ++blk) {
        if (tid == 0) { while (x.sumf[blk] != epoch) { } __threadfence_system(); }
        __syncthreads();
        const int r0 = blk * rows_blk, r1 = min(T, r0 + rows_blk);
        const int total = (r1 - r0) * NC;
        for (int ci = j; ci < total; ci += NG) {
            const int t_rel = ci / NC, c = ci - t_rel * NC;
            const uint4* in_u4 = reinterpret_cast<const uint4*>(x.SUM + (size_t) (r0 + t_rel) * row_bytes + (size_t) c * 272);
            if (tid < 16) reinterpret_cast<uint4*>(rq)[tid] = __ldcv(in_u4 + tid);
            else if (tid == 16) *reinterpret_cast<uint4*>(rd) = __ldcv(in_u4 + 16);
            __syncthreads();
            dst[(size_t) (r0 + t_rel) * ldd + (c << 8) + tid] = (float) rq[tid] * __half2float(rd[warp]);
            __syncthreads();
        }
        __syncthreads();
    }
}

}  // namespace nc
