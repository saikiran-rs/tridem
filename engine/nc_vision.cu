// engine/nc_vision.cu - see nc_vision.hpp
#include "nc_vision.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <cuda_fp16.h>

namespace nc {

#define VCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string("vision: ") + #x + ": " + cudaGetErrorString(e_)); } while (0)
#define VCB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) \
    throw std::runtime_error(std::string("vision: ") + #x + ": cublas status " + std::to_string((int) s_)); } while (0)

namespace {

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- kernels -----------------------------------------------------------------------------------------------------
// The norms give every row to one warp: its 32 lanes hold the row's sum in registers, so there is no shared memory and no
// barrier, and a block of 256 threads works on 8 rows.
#define EACH_ROW(row, rows) for (int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; row < (rows); row += gridDim.x * (blockDim.x / 32))
__device__ __forceinline__ float sum_of_lanes(float v) {
    for (int step = 1; step < 32; step *= 2) v += __shfl_xor_sync(0xffffffffu, v, step);
    return v;
}
__device__ __forceinline__ void put(float& to, float v) { to = v; }
__device__ __forceinline__ void put(__half& to, float v) { to = __float2half(v); }

__global__ void k_deq_bf16(const uint16_t* __restrict__ s, float* __restrict__ d, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        d[i] = __uint_as_float((uint32_t) s[i] << 16);
}
__global__ void k_deq_q8(const uint8_t* __restrict__ s, float* __restrict__ d, size_t nblk) {   // Q8_0: half d, int8 q[32]
    for (size_t b = blockIdx.x * (size_t) (blockDim.x / 32) + threadIdx.x / 32; b < nblk; b += (size_t) gridDim.x * (blockDim.x / 32)) {
        const uint8_t* p = s + b * 34;
        const float sc = __half2float(*reinterpret_cast<const __half*>(p));
        const int j = threadIdx.x & 31;
        d[b * 32 + j] = sc * (float) (int8_t) p[2 + j];
    }
}
// FP16 copies of stored weights (bf16 / q8_0 / f32 -> half)
__global__ void k_deq_bf16_h(const uint16_t* __restrict__ s, __half* __restrict__ d, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        d[i] = __float2half(__uint_as_float((uint32_t) s[i] << 16));
}
__global__ void k_deq_q8_h(const uint8_t* __restrict__ s, __half* __restrict__ d, size_t nblk) {
    for (size_t b = blockIdx.x * (size_t) (blockDim.x / 32) + threadIdx.x / 32; b < nblk; b += (size_t) gridDim.x * (blockDim.x / 32)) {
        const uint8_t* p = s + b * 34;
        const float sc = __half2float(*reinterpret_cast<const __half*>(p));
        const int j = threadIdx.x & 31;
        d[b * 32 + j] = __float2half(sc * (float) (int8_t) p[2 + j]);
    }
}
__global__ void k_f32_h(const float* __restrict__ s, __half* __restrict__ d, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        d[i] = __float2half(s[i]);
}
// 1 / root mean square of a row
__device__ __forceinline__ float rms_factor(const float* row, int dim, float eps) {
    float v = 0.f;
    for (int i = threadIdx.x % 32; i < dim; i += 32) v += row[i] * row[i];
    return 1.f / sqrtf(sum_of_lanes(v) / dim + eps);
}
template <class T>
__global__ void k_norm(const float* __restrict__ x, const float* __restrict__ w, T* __restrict__ y, int rows, int dim, float eps) {
    EACH_ROW(r, rows) {
        const float* from = x + (size_t) r * dim;
        const float f = rms_factor(from, dim, eps);
        for (int i = threadIdx.x % 32; i < dim; i += 32) put(y[(size_t) r * dim + i], from[i] * f * w[i]);
    }
}
// The same for the last norm, and every patch goes to its place in its m x m cell: value d of the patch in corner k
// (reading order) becomes value d * m * m + k of the cell, the order the merge matrix expects
__global__ void k_norm_cells(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ cells, int rows, int dim,
                             float eps, int columns, int m) {
    EACH_ROW(patch, rows) {
        const int py = patch / columns, px = patch % columns, corner = py % m * m + px % m;
        const float* from = x + (size_t) patch * dim;
        float* to = cells + (size_t) (py / m * (columns / m) + px / m) * dim * m * m + corner;
        const float f = rms_factor(from, dim, eps);
        for (int i = threadIdx.x % 32; i < dim; i += 32) to[(size_t) i * m * m] = from[i] * f * w[i];
    }
}
// Softmax with one look at the scores before the shares are written.  A ScoreSum is the sum of e^score over some scores,
// kept as total * e^top with top the largest of them, so nothing overflows; a larger score, or a second sum, only rescales it.
struct ScoreSum { float top, total; };
__device__ __forceinline__ void add(ScoreSum& to, ScoreSum v) {
    const float less = __expf(-fabsf(v.top - to.top));
    to = v.top > to.top ? ScoreSum{v.top, v.total + to.total * less} : ScoreSum{to.top, to.total + v.total * less};
}
// A block takes one row (long, so what is read at a time lies together); its warps meet in shared memory.
__global__ void k_softmax(const float* __restrict__ scores, __half* __restrict__ share, int n) {
    __shared__ ScoreSum of_warp[8];
    const size_t row = (size_t) blockIdx.x * n;
    ScoreSum all = {-FLT_MAX, 0.f};
    for (int i = threadIdx.x; i < n; i += 256) add(all, {scores[row + i], 1.f});
    for (int step = 1; step < 32; step *= 2)
        add(all, {__shfl_xor_sync(0xffffffffu, all.top, step), __shfl_xor_sync(0xffffffffu, all.total, step)});
    if (threadIdx.x % 32 == 0) of_warp[threadIdx.x / 32] = all;
    __syncthreads();
    all = of_warp[0];
    for (int w = 1; w < 8; ++w) add(all, of_warp[w]);
    for (int i = threadIdx.x; i < n; i += 256) share[row + i] = __float2half(__expf(scores[row + i] - all.top) / all.total);
}
// Rotary positions.  A head's values are pairs; the first half of them turns with the patch's row, the second half with
// its column.  turns: (cos, sin) for [row | column][position][pair], so the table grows with the sides, not with the area.
__global__ void k_turn(const float2* __restrict__ q, __half2* __restrict__ out, const float2* __restrict__ turns, unsigned pairs,
                       unsigned patch_pairs, unsigned quarter, unsigned columns, unsigned positions) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += gridDim.x * blockDim.x) {
        const unsigned patch = i / patch_pairs, pair = i % (2 * quarter), by_column = pair >= quarter;
        const unsigned at = by_column ? positions + patch % columns : patch / columns;
        const float2 v = q[i], t = turns[at * quarter + pair % quarter];
        out[i] = __floats2half2_rn(v.x * t.x - v.y * t.y, v.x * t.y + v.y * t.x);
    }
}
__global__ void k_silu_mul_h(const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ o, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float x = g[i];
        o[i] = __float2half(x / (1.f + __expf(-x)) * u[i]);
    }
}
__global__ void k_gelu(float* __restrict__ x, size_t n) {   // the tanh form: v / 2 * (1 + tanh(sqrt(2 / pi) * (v + 0.044715 v^3)))
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.f + tanhf(0.79788456f * v * (1.f + 0.044715f * v * v)));
    }
}

int grid_for(size_t n, int b = 256) { return (int) std::min<size_t>((n + b - 1) / b, 65535); }
int grid_rows(int rows) { return grid_for((size_t) rows, 8); }

}  // namespace

// ---- the tower ---------------------------------------------------------------------------------------------------
Vision::Vision(const std::string& path) : g_(path) {
    if (g_.text("general.architecture") != "clip") throw std::runtime_error(path + ": not a vision projector (clip)");
    if (g_.has("clip.projector_type") && g_.text("clip.projector_type") != "pixtral")
        throw std::runtime_error(path + ": projector " + g_.text("clip.projector_type") + ", expected pixtral");
    VisionHP& h = hp_;
    h.n_embd = (int) g_.whole("clip.vision.embedding_length");
    h.n_ff = (int) g_.whole("clip.vision.feed_forward_length");
    h.n_layer = (int) g_.whole("clip.vision.block_count");
    h.n_head = (int) g_.whole("clip.vision.attention.head_count");
    h.patch = (int) g_.whole("clip.vision.patch_size");
    h.max_size = (int) g_.whole("clip.vision.image_size");
    h.n_out = (int) g_.whole("clip.vision.projection_dim");
    if (g_.has("clip.vision.spatial_merge_size")) h.merge = (int) g_.whole("clip.vision.spatial_merge_size");
    if (g_.has("clip.vision.attention.layer_norm_epsilon")) h.eps = (float) g_.number("clip.vision.attention.layer_norm_epsilon");
    if (g_.has("clip.rope.freq_base")) h.theta = (float) g_.number("clip.rope.freq_base");
    const std::vector<double> mn = g_.numbers("clip.vision.image_mean"), sd = g_.numbers("clip.vision.image_std");
    if (mn.size() == 3 && sd.size() == 3) for (int c = 0; c < 3; ++c) { h.mean[c] = (float) mn[(size_t) c]; h.stdv[c] = (float) sd[(size_t) c]; }
    h.d_head = h.n_embd / h.n_head;
    if (h.d_head * h.n_head != h.n_embd || h.d_head % 4 || h.merge < 1) throw std::runtime_error("vision: bad geometry");
    auto need = [&](const std::string& n, int64_t ne0, int64_t ne1) -> const Weight* {
        const Weight& t = g_.weight(n);
        if (t.packing != GGUF_F32 && t.packing != GGUF_BF16 && t.packing != GGUF_Q8_0 && t.packing != GGUF_F16) throw std::runtime_error("vision: " + n + ": type");
        if (t.dim[0] != ne0 || (ne1 > 0 && t.dim[1] != ne1)) throw std::runtime_error("vision: " + n + ": shape");
        if (t.packing != GGUF_F32) raw_max_ = std::max(raw_max_, t.size);
        return &t;
    };
    const int D = h.n_embd, F = h.n_ff, m2 = h.merge * h.merge;
    patch_ = &g_.weight("v.patch_embd.weight");
    if (patch_->packing != GGUF_F32 || patch_->count() != (int64_t) D * 3 * h.patch * h.patch) throw std::runtime_error("vision: patch_embd");
    ln_pre_ = need("v.pre_ln.weight", D, 0);
    for (int i = 0; i < h.n_layer; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        Lw l;
        l.an = need(p + "ln1.weight", D, 0); l.fn = need(p + "ln2.weight", D, 0);
        l.q = need(p + "attn_q.weight", D, D); l.k = need(p + "attn_k.weight", D, D);
        l.v = need(p + "attn_v.weight", D, D); l.o = need(p + "attn_out.weight", D, D);
        l.gate = need(p + "ffn_gate.weight", D, F); l.up = need(p + "ffn_up.weight", D, F); l.down = need(p + "ffn_down.weight", F, D);
        for (const char* b : {"attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_out.bias", "ffn_up.bias", "ffn_down.bias"})
            if (g_.look_up(p + b)) throw std::runtime_error("vision: biases are not supported (" + p + b + ")");
        L_.push_back(l);
        size_t lb = 0;
        for (const Weight* t : {l.q, l.k, l.v, l.o, l.gate, l.up, l.down}) lb = ((lb + 255) & ~(size_t) 255) + t->size;
        layer_raw_ = std::max(layer_raw_, lb);
    }
    if (h.merge > 1) { pre_norm_ = need("mm.input_norm.weight", D, 0); merger_ = need("mm.patch_merger.weight", (int64_t) D * m2, D); }
    mm1_ = need("mm.1.weight", D, h.n_out);
    mm2_ = need("mm.2.weight", h.n_out, h.n_out);
    if (g_.look_up("mm.1.bias") || g_.look_up("mm.2.bias")) throw std::runtime_error("vision: adapter biases are not supported");
    if (pre_norm_ && pre_norm_->packing != GGUF_F32) throw std::runtime_error("vision: norms must be F32");
}

Vision::~Vision() {
    if (!cst_) return;
    int cur = -1;
    cudaGetDevice(&cur);
    cudaSetDevice(dev_);
    for (int b = 0; b < 2; ++b) { cudaEventDestroy(ready_[b]); cudaEventDestroy(free_[b]); }
    cudaStreamDestroy(cst_);
    if (cur >= 0) cudaSetDevice(cur);
}

std::string Vision::describe() const {
    char b[256];
    std::snprintf(b, sizeof b, "%dL ViT (h=%d, heads=%d, ff=%d, patch=%d, merge=%d, max=%d -> %d), %s weights",
                  hp_.n_layer, hp_.n_embd, hp_.n_head, hp_.n_ff, hp_.patch, hp_.merge, hp_.max_size, hp_.n_out,
                  L_.empty() ? "?" : L_[0].q->packing == GGUF_Q8_0 ? "Q8_0" : L_[0].q->packing == GGUF_BF16 ? "BF16" : "F16/F32");
    return b;
}

PictureSize Vision::size(int w, int h) const { return seen_size(w, h, hp_.max_size, hp_.factor()); }
std::vector<float> Vision::patches(const Picture& p) const { return to_patches(p, size(p.w, p.h), hp_.patch, hp_.mean, hp_.stdv); }

namespace {
struct Carve {
    uint8_t* base; size_t cap, off = 0;
    template <class T> T* get(size_t n) {
        off = (off + 255) & ~(size_t) 255;
        T* r = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += n * sizeof(T);
        if (base && off > cap) throw std::runtime_error("vision: workspace too small");
        return r;
    }
};
constexpr int FC = 1024;                // FFN rows per chunk
constexpr size_t SCORES = 48u << 20;    // attention scores scratch (bytes)
constexpr size_t BLAS_WS = 16u << 20;
int q_chunk(int N, int H) { return std::max(16, std::min(N, (int) (SCORES / sizeof(float) / ((size_t) H * N)) / 16 * 16)); }
}

// the workspace, in carve order (need_bytes and encode must agree)
struct Ws {
    uint8_t* bws; float *x, *t32, *u32; __half *q16, *k16, *v16, *a16, *hb16;
    float* S; __half* P16; float *gb, *ub; __half *gu16, *W16; uint8_t* raw2[2]; float* W; uint8_t* raw; float2* turns; float* wn;
    int qc, fc;
};
static Ws carve(Carve& c, const VisionHP& h, int tw, int th, size_t layer_raw, size_t raw_max) {
    const size_t N = (size_t) (tw / h.patch) * (th / h.patch), D = h.n_embd, F = h.n_ff, Hh = h.n_head;
    const size_t pin = (size_t) 3 * h.patch * h.patch, m2 = (size_t) h.merge * h.merge, O = h.n_out;
    Ws w;
    w.bws = c.get<uint8_t>(BLAS_WS);
    w.x = c.get<float>(N * D); w.t32 = c.get<float>(N * D); w.u32 = c.get<float>(N * D);
    w.q16 = c.get<__half>(N * D); w.k16 = c.get<__half>(N * D); w.v16 = c.get<__half>(N * D);
    w.a16 = c.get<__half>(N * D); w.hb16 = c.get<__half>(N * D);
    w.qc = q_chunk((int) N, (int) Hh);
    w.S = c.get<float>(Hh * (size_t) w.qc * N); w.P16 = c.get<__half>(Hh * (size_t) w.qc * N);
    w.fc = (int) std::min<size_t>(N, FC);
    w.gb = c.get<float>((size_t) w.fc * F); w.ub = c.get<float>((size_t) w.fc * F); w.gu16 = c.get<__half>((size_t) w.fc * F);
    w.W16 = c.get<__half>(4 * D * D + 3 * D * F);
    w.raw2[0] = c.get<uint8_t>(layer_raw); w.raw2[1] = c.get<uint8_t>(layer_raw);
    w.W = c.get<float>(std::max({D * pin, D * D, D * m2 * D, O * (D + O)}));
    w.raw = c.get<uint8_t>(raw_max);
    w.turns = c.get<float2>((size_t) 2 * (std::max(tw, th) / h.patch) * (h.d_head / 4));
    w.wn = c.get<float>(D);
    return w;
}

size_t Vision::need_bytes(int tw, int th) const {
    Carve c{nullptr, 0};
    carve(c, hp_, tw, th, layer_raw_, raw_max_);
    return c.off + 4096;
}

void Vision::encode(const std::vector<float>& patches, int tw, int th, uint8_t* ws, size_t bytes, cudaStream_t st, cublasHandle_t blas, VisOut& out) {
    const double t0 = now_ms();
    double t_up = 0;
    const VisionHP& h = hp_;
    const int ps = h.patch, pw = tw / ps, ph = th / ps, N = pw * ph, D = h.n_embd, F = h.n_ff, H = h.n_head, hd = h.d_head;
    const int m = h.merge, nx = pw / m, ny = ph / m, Nm = nx * ny, O = h.n_out, pin = 3 * ps * ps;
    if (tw % h.factor() || th % h.factor() || tw > h.max_size || th > h.max_size) throw std::runtime_error("vision: picture size");
    if (patches.size() != (size_t) N * pin) throw std::runtime_error("vision: picture data");
    if (bytes < need_bytes(tw, th)) throw std::runtime_error("vision: workspace " + std::to_string(bytes >> 20) + " MiB < " +
                                                            std::to_string(need_bytes(tw, th) >> 20) + " MiB");
    int dev = -1;
    VCK(cudaGetDevice(&dev));
    if (!cst_) {
        VCK(cudaStreamCreateWithFlags(&cst_, cudaStreamNonBlocking));
        for (int b = 0; b < 2; ++b) {
            VCK(cudaEventCreateWithFlags(&ready_[b], cudaEventDisableTiming));
            VCK(cudaEventCreateWithFlags(&free_[b], cudaEventDisableTiming));
        }
        dev_ = dev;
    } else if (dev != dev_) {
        throw std::runtime_error("vision: the tower runs on card " + std::to_string(dev_) + " only");
    }
    Carve c{ws, bytes};
    const Ws w = carve(c, h, tw, th, layer_raw_, raw_max_);
    VCB(cublasSetStream(blas, st));
    VCB(cublasSetWorkspace(blas, w.bws, BLAS_WS));
    VCB(cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH));
    float* const W = w.W;

    // a stem / adapter weight to FP32 at dst (compute stream)
    auto up = [&](const Weight* t, float* dst) {
        const double a = now_ms();
        if (t->packing == GGUF_F32) {
            VCK(cudaMemcpyAsync(dst, t->data, t->size, cudaMemcpyHostToDevice, st));
        } else {
            VCK(cudaMemcpyAsync(w.raw, t->data, t->size, cudaMemcpyHostToDevice, st));
            const size_t n = (size_t) t->count();
            if (t->packing == GGUF_BF16) k_deq_bf16<<<grid_for(n), 256, 0, st>>>((const uint16_t*) w.raw, dst, n);
            else if (t->packing == GGUF_Q8_0) k_deq_q8<<<grid_for(n / 32, 8), 256, 0, st>>>(w.raw, dst, n / 32);
            else throw std::runtime_error("vision: F16 stem/adapter weights are not supported");
            VCK(cudaGetLastError());
        }
        t_up += now_ms() - a;
    };
    // one block's 7 matrices, as stored, into staging buffer il & 1 (copy stream)
    auto issue = [&](int il) {
        const double a = now_ms();
        const int b = il & 1;
        const Lw& l = L_[(size_t) il];
        VCK(cudaStreamWaitEvent(cst_, free_[b], 0));
        size_t off = 0;
        for (const Weight* t : {l.q, l.k, l.v, l.o, l.gate, l.up, l.down}) {
            off = (off + 255) & ~(size_t) 255;
            VCK(cudaMemcpyAsync(w.raw2[b] + off, t->data, t->size, cudaMemcpyHostToDevice, cst_));
            off += t->size;
        }
        VCK(cudaEventRecord(ready_[b], cst_));
        t_up += now_ms() - a;
    };
    // staging -> FP16 matrix (compute stream)
    auto deq = [&](const Weight* t, const uint8_t* src, __half* dst) {
        const size_t n = (size_t) t->count();
        if (t->packing == GGUF_Q8_0) k_deq_q8_h<<<grid_for(n / 32, 8), 256, 0, st>>>(src, dst, n / 32);
        else if (t->packing == GGUF_BF16) k_deq_bf16_h<<<grid_for(n), 256, 0, st>>>((const uint16_t*) src, dst, n);
        else if (t->packing == GGUF_F32) k_f32_h<<<grid_for(n), 256, 0, st>>>((const float*) src, dst, n);
        else VCK(cudaMemcpyAsync(dst, src, n * sizeof(__half), cudaMemcpyDeviceToDevice, st));
        VCK(cudaGetLastError());
    };
    // FP32: Y[T][n] (ldy) = X[T][kk] (ldx) . W[n][kk]^T (+ beta Y)
    auto gemm = [&](const float* Wm, int n, int kk, const float* X, int ldx, float* Y, int ldy, int T, float beta) {
        const float one = 1.f;
        VCB(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, T, kk, &one, Wm, kk, X, ldx, &beta, Y, ldy));
    };
    // FP16 inputs, FP32 accumulation; Y is FP32 or FP16
    auto hgemm = [&](const __half* Wm, int n, int kk, const __half* X, int ldx, void* Y, cudaDataType yt, int ldy, int T, float beta) {
        const float one = 1.f;
        VCB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, T, kk, &one, Wm, CUDA_R_16F, kk, X, CUDA_R_16F, ldx, &beta, Y, yt, ldy,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };

    issue(0);
    if (h.n_layer > 1) issue(1);
    VCK(cudaMemcpyAsync(w.u32, patches.data(), sizeof(float) * patches.size(), cudaMemcpyHostToDevice, st));
    // rotary positions: a head's frequencies theta^(-2 j / hd) go by turns to the rows (even j) and the columns (odd j)
    const int positions = std::max(pw, ph), quarter = hd / 4;
    {
        std::vector<float2> turns((size_t) 2 * positions * quarter);
        for (int side = 0; side < 2; ++side)
            for (int k = 0; k < quarter; ++k) {
                const double speed = std::pow((double) h.theta, -2.0 * (2 * k + side) / hd);
                for (int at = 0; at < positions; ++at)
                    turns[(size_t) (side * positions + at) * quarter + k] = {(float) std::cos(at * speed), (float) std::sin(at * speed)};
            }
        VCK(cudaMemcpyAsync(w.turns, turns.data(), sizeof(float2) * turns.size(), cudaMemcpyHostToDevice, st));
        VCK(cudaStreamSynchronize(st));   // the host table goes out of scope
    }
    auto turn = [&](const float* from, __half* to) {
        const unsigned pairs = (unsigned) N * (D / 2);
        k_turn<<<grid_for(pairs), 256, 0, st>>>((const float2*) from, (__half2*) to, w.turns, pairs, D / 2, quarter, pw, positions);
    };
    // patches -> patch conv -> ln_pre (FP32)
    float* const x = w.x;
    up(patch_, W);
    gemm(W, D, pin, w.u32, pin, w.t32, D, N, 0.f);
    up(ln_pre_, w.wn);
    k_norm<<<grid_rows(N), 256, 0, st>>>(w.t32, w.wn, x, N, D, h.eps);
    VCK(cudaGetLastError());

    const float scale = (float) (1.0 / std::sqrt((double) hd)), one = 1.f, zero = 0.f;   // double: no sqrtf@GLIBC_2.43
    __half *wq = w.W16, *wk = wq + (size_t) D * D, *wv = wk + (size_t) D * D, *wo = wv + (size_t) D * D;
    __half *wg = wo + (size_t) D * D, *wu = wg + (size_t) D * F, *wd = wu + (size_t) D * F;
    for (int il = 0; il < h.n_layer; ++il) {
        const Lw& l = L_[(size_t) il];
        const int b = il & 1;
        VCK(cudaStreamWaitEvent(st, ready_[b], 0));
        {
            size_t off = 0;
            __half* dst[7] = {wq, wk, wv, wo, wg, wu, wd};
            int i = 0;
            for (const Weight* t : {l.q, l.k, l.v, l.o, l.gate, l.up, l.down}) {
                off = (off + 255) & ~(size_t) 255;
                deq(t, w.raw2[b] + off, dst[i++]);
                off += t->size;
            }
        }
        VCK(cudaEventRecord(free_[b], st));
        // attention
        up(l.an, w.wn);
        k_norm<<<grid_rows(N), 256, 0, st>>>(x, w.wn, w.hb16, N, D, h.eps);
        hgemm(wq, D, D, w.hb16, D, w.t32, CUDA_R_32F, D, N, 0.f);
        turn(w.t32, w.q16);
        hgemm(wk, D, D, w.hb16, D, w.t32, CUDA_R_32F, D, N, 0.f);
        turn(w.t32, w.k16);
        hgemm(wv, D, D, w.hb16, D, w.v16, CUDA_R_16F, D, N, 0.f);
        for (int q0 = 0; q0 < N; q0 += w.qc) {
            const int n = std::min(w.qc, N - q0);
            VCB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, n, hd, &scale, w.k16, CUDA_R_16F, D, hd,
                                           w.q16 + (size_t) q0 * D, CUDA_R_16F, D, hd, &zero, w.S, CUDA_R_32F, N, (long long) N * n,
                                           H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            k_softmax<<<H * n, 256, 0, st>>>(w.S, w.P16, N);
            VCB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, n, N, &one, w.v16, CUDA_R_16F, D, hd,
                                           w.P16, CUDA_R_16F, N, (long long) N * n, &zero, w.a16 + (size_t) q0 * D, CUDA_R_16F, D, hd,
                                           H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        hgemm(wo, D, D, w.a16, D, x, CUDA_R_32F, D, N, 1.f);   // x += attention
        // SwiGLU FFN
        up(l.fn, w.wn);
        k_norm<<<grid_rows(N), 256, 0, st>>>(x, w.wn, w.hb16, N, D, h.eps);
        for (int t0 = 0; t0 < N; t0 += w.fc) {
            const int tb = std::min(w.fc, N - t0);
            hgemm(wg, F, D, w.hb16 + (size_t) t0 * D, D, w.gb, CUDA_R_32F, F, tb, 0.f);
            hgemm(wu, F, D, w.hb16 + (size_t) t0 * D, D, w.ub, CUDA_R_32F, F, tb, 0.f);
            k_silu_mul_h<<<grid_for((size_t) tb * F), 256, 0, st>>>(w.gb, w.ub, w.gu16, (size_t) tb * F);
            hgemm(wd, D, F, w.gu16, F, x + (size_t) t0 * D, CUDA_R_32F, D, tb, 1.f);   // x += ffn
        }
        VCK(cudaGetLastError());
        if (il + 2 < h.n_layer) issue(il + 2);   // while this block computes
    }
    // pre-projector norm, 2x2 merge, adapter (w_in, GELU, w_out), FP32
    const float* ain = x;
    float* res = w.t32;
    if (m > 1) {
        up(pre_norm_, w.wn);
        k_norm_cells<<<grid_rows(N), 256, 0, st>>>(x, w.wn, w.u32, N, D, h.eps, pw, m);
        up(merger_, W);
        gemm(W, D, D * m * m, w.u32, D * m * m, x, D, Nm, 0.f);
        ain = x;
    }
    up(mm1_, W);
    gemm(W, O, D, ain, D, w.t32, O, Nm, 0.f);
    k_gelu<<<grid_for((size_t) Nm * O), 256, 0, st>>>(w.t32, (size_t) Nm * O);
    up(mm2_, W);
    gemm(W, O, O, w.t32, O, w.u32, O, Nm, 0.f);
    res = w.u32;
    VCK(cudaGetLastError());
    out.nx = nx; out.ny = ny; out.n_out = O;
    out.embd.resize((size_t) Nm * O);
    VCK(cudaMemcpyAsync(out.embd.data(), res, sizeof(float) * out.embd.size(), cudaMemcpyDeviceToHost, st));
    VCK(cudaStreamSynchronize(st));
    last_ms = now_ms() - t0;
    last_upload_ms = t_up;
}

}  // namespace nc
