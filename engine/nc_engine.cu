// engine/nc_engine.cu - tridem-engine: Mistral 5 Nano (NemoChonk-Nano-95B-A7B) on 1..4 CUDA cards.
//
// Tensor parallel for every dense weight (GDP heads, MQA q heads, dense/shared FFN rows, latent_up rows, output rows),
// expert parallel for the routed experts (each card holds whole experts; the rest run on the CPU from the GGUF bytes),
// two all-reduces per layer through host-mapped memory (GeForce cards have no P2P): A after the mixer (wo partials +
// routed latent partials, the CPU's part included), B after the FFN.  Every card keeps the full hyper-connection
// streams and sums the partials in the same order, so the cards stay bit-identical.
#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <memory>
#include <random>
#include <sstream>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "nc_cpu.hpp"
#include "nc_draft.hpp"
#include "nc_vision.hpp"
#include "nc_dense.hpp"
#include "nc_weights.hpp"
#include "nc_kernels.cuh"
#include "nc_prefill.cuh"
#include <cublas_v2.h>
#include "nc_model.hpp"

namespace nc {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } } while (0)

constexpr int NSLOT = 4;
constexpr int XW_A = N_EMBD + LATENT;   // all-reduce A row width

// A kernel launch returns nothing: one that asks for more than a card allows is skipped, and only this tells.  Called once per pass.
static void launched() {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess && e != cudaErrorNotReady) throw std::runtime_error(std::string("a kernel could not be launched: ") + cudaGetErrorString(e));
}
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Opts {
    std::string gguf;
    std::vector<int> cards;     // empty = every card found, up to four
    int ctx = 65536;
    int bank_hot = 0;  // --bank-hot N: full --ctx per slot, first N tokens in VRAM
    int cpu_threads = 10;
    std::vector<int> cpu_list;
    int reserve_mib = 400;
    bool q8 = true;            // dense weights as Q8_0 in VRAM (--dense bf16 keeps the GGUF's BF16)
    bool mqa_split = true;     // MQA q heads split over the cards (each holds the K/V/indexer caches); 0 = one owner per layer
    std::string profile_in, profile_out;
    std::string mtp;           // the MTP head GGUF (layer 40): drafting
    int spec = 2;              // drafts per verify round (0 = no drafting); with --parallel the most in a row, the plan picks how many
    float draft_bar = 0;       // --draft-bar: 0 = learned while running, 1e-6 = always --spec drafts, else a fixed bar (nc_draft.hpp)
    bool repeat = true;        // --repeat 0|1: also guess from text the conversation already holds (--parallel)
    int draft_vocab = 65536;   // the draft head reads the first rows of card 0's output slice
    // run mode
    std::vector<int> ids;
    int n_gen = 0;
    std::string dump;   // logits of the last prompt row
    std::string dump_all;      // logits of every prompt row (float32 [n][262144])
    std::string dump_layers;   // debug: card 0's sumA / sumB / streams after every layer of the first forward
    bool serve = false;
    float temp = 0.f, min_p = 0.f;   // --ids test sampling (0 = greedy)
    int pf_T = 0;              // prompt chunk rows for the batched prefill (0 = prompts go through forward())
    bool pf_auto = false;      // a smaller chunk when its work space would take too much of the experts' VRAM
    int pf_scap = 64;          // host experts staged at once per card in a prompt
    int pf_min = 64;           // serve: prompts with fewer new tokens use forward()
    int parallel = 1;
    int park_mib = 0;          // --park-mib: pinned RAM for conversations pushed out of their slot (0 = off)
    int park_min = 256;        // --park-min: shortest conversation worth parking (tokens)
    bool kv_q8 = false;        // --kv q8: K/V/indexer cache as int8 + fp16 scale per 32 values (half the memory)          // serve: conversations at once (slots); their K/V share the --ctx pool of 64-token pages
    uint64_t seed = 1;
    std::string mmproj;        // --mmproj: the vision tower GGUF (pictures; --parallel only)
    int vis_card = 0;          // --vision-card: whose prompt scratch the tower runs in
    int vis_cache_mib = 256;   // --vision-cache-mib: pinned RAM for picture rows (recent pictures stay)
};

// --------------------------------------------------------------------------------------------------- host weight views
static HostMat hm(const ModelFile& g, const std::string& name) {
    const Weight& w = g.weight(name);
    HostMat m;
    m.p = w.data; m.type = w.packing; m.cols = w.dim[0]; m.rows = w.dim[1] * w.dim[2] * w.dim[3];
    m.row_bytes = packed_size(w.packing, w.dim[0]);
    return m;
}

// a dense matrix on a card: BF16 rows, or Q8_0 split into int8 rows + fp16 scales per 32
static bool dense_s8() { static const bool on = !std::getenv("NC_PF_S8D") || std::atoi(std::getenv("NC_PF_S8D")) != 0; return on; }
// Four neighbouring Q8_0 blocks get one scale (the prompt path's int8 product needs it): values and scales are rewritten in place, decode
// uses the same ones.  Returns the scales by step.
static std::vector<__half> q8_group128(std::vector<int8_t>& q, std::vector<__half>& d, int K) {
    const size_t rows = q.size() / (size_t) K, nb = (size_t) K / 32, ln = (rows + 127) & ~(size_t) 127;
    std::vector<__half> g(ln * (nb / 4), __float2half(0.f));
    auto work = [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r)
            for (size_t b = 0; b < nb / 4; ++b) {
                int8_t* v = q.data() + r * (size_t) K + b * 128; __half* s = d.data() + r * nb + b * 4;
                float f[4], m = 0.f;
                for (int i = 0; i < 4; ++i) {
                    f[i] = __half2float(s[i]); int a = 0;
                    for (int j = 0; j < 32; ++j) a = std::max(a, std::abs((int) v[i * 32 + j]));
                    m = std::max(m, std::fabs(f[i]) * (float) a);
                }
                __half h = __float2half_rn(m * (1.f / 127.f)); float hf = __half2float(h);
                if (hf > 0.f && m > 127.49f * hf) { h = __float2half_ru(m * (1.f / 127.f)); hf = __half2float(h); }   // (a tiny scale rounded down)
                for (int i = 0; i < 4; ++i) {
                    const float k = hf > 0.f ? f[i] / hf : 0.f;
                    for (int j = 0; j < 32; ++j) v[i * 32 + j] = (int8_t) std::max(-127.f, std::min(127.f, std::nearbyintf((float) v[i * 32 + j] * k)));
                    s[i] = h;
                }
                g[b * ln + r] = h;
            }
    };
    const size_t nt = std::max<size_t>(1, std::min<size_t>(8, rows / 256)); std::vector<std::thread> th;
    for (size_t t = 1; t < nt; ++t) th.emplace_back(work, rows * t / nt, rows * (t + 1) / nt);
    work(0, rows / nt);
    for (auto& t : th) t.join();
    return g;
}
struct Mat { const uint16_t* bf = nullptr; const int8_t* q = nullptr; const __half* d = nullptr; int ld = 0; size_t rows = 0; const __half* g = nullptr; int gl = 0; DSegs pk{}; };
// g: one scale per 128 values, by step [K/128][gl = rows up to a multiple of 128]; pk.n > 0: packed (nc_dense.hpp), then q and d are not there

// the card that holds MQA layer il: the k-th MQA layer goes to card (k + 1) % G (card 0 keeps one fewer: it gets the MTP block)
static int mqa_owner(int il, int G) {
    int k = 0;
    for (int j = 0; j < il; ++j) if (mixer_of(j) == MIX_MQA) ++k;
    return (k + 1) % G;
}
static std::vector<int64_t> range_rows(int64_t r0, int64_t n) { std::vector<int64_t> v((size_t) n); for (int64_t i = 0; i < n; ++i) v[(size_t) i] = r0 + i; return v; }
static std::vector<float> f32_vec(const ModelFile& g, const std::string& name) {
    const Weight& w = g.weight(name);
    if (w.packing != GGUF_F32) throw std::runtime_error(name + ": expected F32");
    std::vector<float> v((size_t) w.count());
    std::memcpy(v.data(), w.data, v.size() * 4);
    return v;
}

// ------------------------------------------------------------------------------------------------------------- device
struct Layer {
    Mixer mix; Ffn ffn;
    float *attn_norm = nullptr, *hc_attn_read = nullptr, *hc_attn_mix = nullptr, *hc_attn_write = nullptr;
    float *ffn_norm = nullptr, *hc_ffn_read = nullptr, *hc_ffn_mix = nullptr, *hc_ffn_write = nullptr;
    float *hc_moe_read = nullptr, *pre_exp_norm = nullptr;
    // GDP (this card's heads)
    Mat gproj; int gproj_rows = 0;
    float *conv_w = nullptr, *ssm_a = nullptr, *dt_b = nullptr, *ssm_norm = nullptr;
    Mat gwo;   // [3072][HL*64]
    float *conv_hist = nullptr, *state_hist = nullptr;   // [MAXT] rows of the conv state / recurrent state (rollback)
    float *sconv = nullptr, *sstate = nullptr;           // --parallel: each slot's committed conv state / recurrent state
    // MQA: the whole layer (16 q heads, K/V, indexer) on one card, its owner; or (owner -2) this card's q heads mq_h
    // with the full K/V/indexer on every card
    int bank_layer = -1;
    int owner = -1, mq_h = MQA_H;
    Mat mproj; int mproj_rows = 0;   // [q 16 heads | k | v | ik]
    float *ik_w = nullptr, *ik_b = nullptr, *iq_w = nullptr, *iq_b = nullptr, *iproj = nullptr;
    Mat iqb;   // [512][3072]
    Mat mwo;   // [3072][4096]
    __half *kc = nullptr, *vc = nullptr, *ic = nullptr;
    int8_t *kq = nullptr, *vq = nullptr, *iq8 = nullptr; __half *kd = nullptr, *vd = nullptr, *idd = nullptr;   // --kv q8
    // dense FFN
    Mat up, down; int up_rows = 0;
    // MoE
    float *router = nullptr, *probs_b = nullptr, *routed_norm = nullptr;
    __half *router_h = nullptr;
    Mat lat_down, sh_up, sh_down, lat_up;
    int sh_rows = 0, lu_r0 = 0, lu_r1 = 0;
    int* slot = nullptr;       // device [512]
    int* hsl = nullptr;        // device [512]: every expert's place in RAM (hslot), for k_fetch
    // host: the experts no card holds, repacked in the pinned host pool (index per expert, -1 = on a card)
    std::vector<int> hslot;
    std::vector<int8_t> on_gpu;   // union over the cards
    std::vector<int> slot_h;      // host copy of this card's slot table
    // prompts: ownership (slot >= 0, -2 = a host expert this card streams, -1 = another card) and its host share
    int* pf_own = nullptr;
    std::vector<int> pf_host;
    std::vector<const uint8_t*> pf_src;
};

// batched prompt scratch of a card (alloc_pf)
struct Pf {
    bool on = false;
    int T = 0, R = 0, hcap = 0, scap = 0;
    float *S = nullptr, *c32 = nullptr, *sc32 = nullptr, *proj = nullptr, *rec = nullptr, *ffh32 = nullptr, *O = nullptr;
    float *partA = nullptr, *sumA = nullptr, *rlog = nullptr, *wts = nullptr, *latent = nullptr, *iq = nullptr, *iw = nullptr, *ikn = nullptr;
    float *isc = nullptr, *pm = nullptr, *pl = nullptr, *po = nullptr, *hist_new = nullptr;
    size_t rec_floats = 0, w16_n = 0;
    __half *c16 = nullptr, *s16 = nullptr, *g16 = nullptr, *w16 = nullptr;
    int *ids = nullptr, *tok = nullptr, *isel = nullptr, *plist = nullptr, *cnt = nullptr, *cur = nullptr, *off = nullptr;
    __nv_bfloat16* H = nullptr;
    uint8_t* stage = nullptr;
    MoeTile* tiles = nullptr;
    unsigned* xcnt = nullptr;   // pipelined exchange: block arrivals
    cublasHandle_t blas = nullptr;
    uint8_t* blas_ws = nullptr;
    int *h_cnt = nullptr, *h_off = nullptr;
    MoeTile* h_tiles = nullptr;
    cudaEvent_t ev = nullptr;
    cudaStream_t cs = nullptr;               // host-expert staging copies
    int borrow0 = 0;                         // pool slots >= borrow0 can be borrowed for the scratch while a prompt is read
    int low = 0;                             // the ones this prompt takes: slots >= low (a short prompt needs less scratch)
    size_t max_proj = 0;
    uint8_t* bpool = nullptr;                // pinned copies of the borrowed slots (inside the host pool, from slot bbase on)
    int bbase = 0;
    cudaStream_t rst = nullptr;              // the borrowed slots' restore after a prompt (in the background)
    cudaEvent_t rev = nullptr, rev0 = nullptr;
    struct Back { int slot, host; size_t n; float s; };   // an expert on its way back: units in the pool / the host pool, bytes
    std::vector<Back> back; size_t nback = 0;             // the restore, the hottest first, and how many were sent
    // the staging buffer is a ring of blocks of STAGE_BLK experts: copied / consumed, and how many were sent so far
    static constexpr int STAGE_BLK = 16, STAGE_MAX = 16;
    cudaEvent_t cdone[STAGE_MAX] = {}, gdone[STAGE_MAX] = {};
    int nblk = 0; uint32_t bq = 0;
    struct Ahead { int e, blk, at; };          // experts of MoE layer ahead_il sent before its routing was known
    std::vector<Ahead> ahead; int ahead_il = -1;
    // the CPU's share of a prompt's experts (card 0): routing and latents down, the sums up
    float *h_lat = nullptr, *h_wts = nullptr, *h_sum = nullptr; int* h_ids = nullptr;
    cudaEvent_t lrdy = nullptr, lhost = nullptr, mixed = nullptr, sumup = nullptr;
    cudaStream_t xd = nullptr, xh = nullptr;   // DMA exchange streams (D2H / H2D)
    cudaEvent_t xpack[2] = {}, xh2d[2] = {}, xd2h[2][128] = {};
    bool xd2h_used = false;
};

struct Card {
    Banks bank;
    int mirror_slots=0, mirror_base=0;
    uint8_t* mirror=nullptr;
    struct Displaced { int il, e, slot; };
    std::vector<Displaced> displaced;        // experts whose slots the KV banks took, highest slot first
    int dev = 0, idx = 0;
    cudaStream_t st = nullptr;
    // experts this card fetches from RAM during a step (k_fetch): staging slots, the table naming them, the stream beside the main one
    int *slots = nullptr, *hsls = nullptr;   // every layer's slot and hsl, one after the other
    cudaStream_t fst = nullptr; cudaEvent_t froute = nullptr, fdone = nullptr; uint8_t* fstage = nullptr; int* fslot = nullptr;
    std::vector<Layer> L;
    int HL = 0, h0 = 0;        // GDP heads
    int HQL = 0, q0 = 0;       // MQA q heads
    int ff0 = 0, ffn_rows = 0; // dense FFN rows
    int out_r0 = 0, out_rows = 0;
    Mat outw;
    float *hc_head = nullptr, *out_norm = nullptr;
    uint8_t* pool = nullptr; int n_slots = 0;
    // scratch
    float *S = nullptr, *cur = nullptr, *sc = nullptr, *xf = nullptr, *proj = nullptr, *gout = nullptr;
    float *partA = nullptr, *sumA = nullptr, *partB = nullptr, *sumB = nullptr;
    float *rlog = nullptr, *wts = nullptr, *latent = nullptr, *hd = nullptr, *hp = nullptr, *ffh = nullptr, *lnorm = nullptr;
    int* ids = nullptr;
    int8_t* hq = nullptr;
    float *ikn = nullptr, *iqn = nullptr, *iq = nullptr, *iw = nullptr, *isc = nullptr;
    int* isel = nullptr;
    int8_t* xq = nullptr; float* xd = nullptr;
    int8_t* xq2 = nullptr; float* xd2 = nullptr;
    uint32_t *tk_hist = nullptr, *tk_state = nullptr, *tk_gcnt = nullptr, *tk_eqc = nullptr;
    int* tk_eq = nullptr;
    int tk_rows = 0, tk_eq_cap = 0;
    float *pm = nullptr, *pl = nullptr, *po = nullptr, *att = nullptr;
    ValueBlock* sparse=nullptr;
    float* logits = nullptr;   // [MAXT][out_rows]
    ExpMx4cWork* exp_mx4c = nullptr;
    float *gs_bmax = nullptr, *gs_gmax = nullptr, *gs_glmax = nullptr;
    int *gs_bidx = nullptr, *gs_gidx = nullptr, *gs_gamax = nullptr;
    int* pt = nullptr;         // the K/V page table [slots][mp]
    int* pgl = nullptr;        // a page list (kv_save / kv_load) [mp]
    int* rmeta = nullptr;      // per-row metadata of a parallel forward: rpos | rslot | seg | commit rows | commit slots (MAXT each)
    GdpSlotPtr* gdpp = nullptr; int n_gdp = 0;   // the GDP layers' history / slot buffers (commit)
    Pf pf;
    size_t used = 0;
    template <class T> T* alloc(size_t n) {
        void* p = nullptr;
        CK(cudaMalloc(&p, n * sizeof(T)));
        used += n * sizeof(T);
        return (T*) p;
    }
    template <class T> T* up_vec(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    Mat up_mat(const std::vector<float>& v, int K, bool q8) {
        Mat m; m.ld = K; m.rows = v.size() / (size_t) K;
        if (!q8) {
            std::vector<uint16_t> b(v.size());
            for (size_t i = 0; i < v.size(); ++i) b[i] = f32_bf16(v[i]);
            m.bf = up_vec(b); return m;
        }
        std::vector<int8_t> q; std::vector<__half> d;
        quant_q8(v, K, q, d);
        if (dense_s8() && K % 128 == 0) { m.g = up_vec(q8_group128(q, d, K)); m.gl = (int) ((m.rows + 127) & ~(size_t) 127); }
        m.q = up_vec(q); m.d = up_vec(d);
        return m;
    }
    // rows of one or more tensors as one matrix: in the file's own 4 to 6 bits if it has such, else 8 bits
    Mat up_dense(const std::vector<DensePiece>& ps, int K, bool q8) {
        static const bool on = !std::getenv("NC_DENSE_PACK") || std::atoi(std::getenv("NC_DENSE_PACK")) != 0;
        bool small = false, fits = q8 && on && K % 256 == 0 && (int) ps.size() <= DSEG_MAX;
        for (const DensePiece& p : ps) { small |= dense_fmt_of(p.m.type) != DF_Q8; fits &= p.nc == K; }
        if (!small || !fits) {
            std::vector<float> v;
            for (const DensePiece& p : ps) gather(p.m, p.rows, p.c0, p.nc, v);
            return up_mat(v, K, q8);
        }
        Mat m; m.ld = K;
        for (const DensePiece& p : ps) {
            int f = p.c0 % 256 ? DF_Q8 : dense_fmt_of(p.m.type);
            DSeg& g = m.pk.s[m.pk.n++]; g.r0 = (int) m.rows; g.fmt = f; m.rows += p.rows.size(); g.r1 = (int) m.rows;
            if (f == DF_Q8) {
                std::vector<float> v; std::vector<int8_t> q; std::vector<__half> d;
                gather(p.m, p.rows, p.c0, p.nc, v); quant_q8(v, K, q, d);
                g.w = (const uint8_t*) up_vec(q); g.s = (const uint8_t*) up_vec(d);
                continue;
            }
            const size_t cr = df_code_row(f, K), sr = df_scale_row(f, K), sz = packed_size(p.m.type, 256);
            std::vector<uint8_t> w(cr * p.rows.size()), sc(sr * p.rows.size());
#pragma omp parallel for schedule(static)
            for (long long r = 0; r < (long long) p.rows.size(); ++r)
                pack_row(f, p.m.p + (size_t) p.rows[(size_t) r] * p.m.row_bytes + (size_t) (p.c0 / 256) * sz, K, w.data() + (size_t) r * cr, sc.data() + (size_t) r * sr);
            g.w = up_vec(w); g.s = up_vec(sc);
        }
        return m;
    }
};

// ------------------------------------------------------------------------------------------------------------ launchers
template <bool ACC>
static void gemv(cudaStream_t s, const uint16_t* W, int ldw, const float* x, int ldx, float* y, int ldy, int N, int K, int T) {
    if (T > 8) {   // in pieces of 8 rows
        for (int t0 = 0; t0 < T; t0 += 8) gemv<ACC>(s, W, ldw, x + (size_t) t0 * ldx, ldx, y + (size_t) t0 * ldy, ldy, N, K, std::min(8, T - t0));
        return;
    }
    const dim3 g((unsigned) ((N + 7) / 8)), b(256);
    switch (T) {
#define C_(n) case n: k_gemv_bf16<n, ACC><<<g, b, 0, s>>>(W, ldw, x, ldx, y, ldy, N, K); break;
        C_(1) C_(2) C_(3) C_(4) C_(5) C_(6) C_(7) C_(8)
#undef C_
        default: throw std::runtime_error("gemv T");
    }
}
template <bool ACC>
static void gemv(cudaStream_t s, const Mat& W, const float* x, int ldx, float* y, int ldy, int N, int K, int T) {
    if (W.pk.n) throw std::runtime_error("a packed matrix needs 8-bit activations");
    if (W.bf) { gemv<ACC>(s, W.bf, W.ld, x, ldx, y, ldy, N, K, T); return; }
    if (T > 8) {
        for (int t0 = 0; t0 < T; t0 += 8) gemv<ACC>(s, W, x + (size_t) t0 * ldx, ldx, y + (size_t) t0 * ldy, ldy, N, K, std::min(8, T - t0));
        return;
    }
    static const int mma_min = std::getenv("NC_MMA_MIN") ? std::atoi(std::getenv("NC_MMA_MIN")) : 2;
    if (T >= mma_min && T <= 8 && (ldx & 3) == 0) {
        k_gemv_q8_mma<ACC><<<(unsigned) ((N + 15) / 16), 128, 0, s>>>(W.q, W.d, W.ld, x, ldx, y, ldy, N, K, T);
        return;
    }
    const dim3 g((unsigned) ((N + 7) / 8)), b(256);
    switch (T) {
#define C_(n) case n: k_gemv_q8<n, ACC><<<g, b, 0, s>>>(W.q, W.d, W.ld, x, ldx, y, ldy, N, K); break;
        C_(1) C_(2) C_(3) C_(4) C_(5) C_(6) C_(7) C_(8)
#undef C_
        default: throw std::runtime_error("gemv T");
    }
}
template <bool ACC, bool RELU2C = false>
static void gemv_i8(cudaStream_t s, const Mat& W, const float* x, int ldx, float* y, int ldy, int N, int K, int T,
                    int8_t* xq, float* xd, bool preq = false) {
    if (W.pk.n) {
        if (!xq || !xd) throw std::runtime_error("a packed matrix needs 8-bit activations");
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int t = std::min(8, T - t0);
            const int8_t* q = xq; const float* d = xd; float* yy = y + (size_t) t0 * ldy;
            if (!preq || T > 8) k_quant_x_q8<<<(unsigned) ((t * (K >> 5) + 7) / 8), 256, 0, s>>>(x + (size_t) t0 * ldx, ldx, xq, xd, t, K);
            if (t == 1 || (t <= 4 && K >= 1024)) {   // up to 4 rows the row-wise kernel reads at full memory speed
                const unsigned nb = (unsigned) ((N + 1) / 2);
                if (t == 1)      k_gemv_packed<1, ACC, RELU2C><<<nb, 128, 0, s>>>(W.pk, q, d, yy, ldy, N, K);
                else if (t == 2) k_gemv_packed<2, ACC, RELU2C><<<nb, 128, 0, s>>>(W.pk, q, d, yy, ldy, N, K);
                else if (t == 3) k_gemv_packed<3, ACC, RELU2C><<<nb, 128, 0, s>>>(W.pk, q, d, yy, ldy, N, K);
                else             k_gemv_packed<4, ACC, RELU2C><<<nb, 128, 0, s>>>(W.pk, q, d, yy, ldy, N, K);
                continue;
            }
            unsigned nb = 0;
            for (int g = 0; g < W.pk.n && W.pk.s[g].r0 < N; ++g) nb += (unsigned) (std::min(W.pk.s[g].r1, N) - W.pk.s[g].r0 + 15) / 16;
            k_gemv_packed_mma<ACC, RELU2C><<<nb, 128, 0, s>>>(W.pk, q, d, yy, ldy, N, K, t);
        }
        return;
    }
    if (W.bf) {
        if constexpr (RELU2C) throw std::runtime_error("gemv_i8 RELU2C requires Q8");
        gemv<ACC>(s, W.bf, W.ld, x, ldx, y, ldy, N, K, T);
        return;
    }
    if (T > 8) {
        for (int t0 = 0; t0 < T; t0 += 8) gemv_i8<ACC, RELU2C>(s, W, x + (size_t) t0 * ldx, ldx, y + (size_t) t0 * ldy, ldy, N, K, std::min(8, T - t0), xq, xd, false);
        return;
    }
    static const bool old_gemv = std::getenv("NC_OLD_GEMV") != nullptr && std::atoi(std::getenv("NC_OLD_GEMV")) != 0;
    static const bool use_mma_s8 = !std::getenv("NC_MMA_S8") || std::atoi(std::getenv("NC_MMA_S8")) != 0;
    static const int mma_min = std::getenv("NC_MMA_MIN") ? std::atoi(std::getenv("NC_MMA_MIN")) : 2;
    static const int i8_wpr = std::getenv("NC_I8_WPR") ? std::atoi(std::getenv("NC_I8_WPR")) : 2;
    if (old_gemv || (K & 31) != 0 || !xq || !xd) {
        if (T >= mma_min && T <= 8 && (ldx & 3) == 0 && !RELU2C) {
            k_gemv_q8_mma<ACC><<<(unsigned) ((N + 15) / 16), 128, 0, s>>>(W.q, W.d, W.ld, x, ldx, y, ldy, N, K, T);
        } else {
            const dim3 g((unsigned) ((N + 7) / 8)), b(256);
            switch (T) {
#define C_(n) case n: k_gemv_q8<n, ACC><<<g, b, 0, s>>>(W.q, W.d, W.ld, x, ldx, y, ldy, N, K); break;
                C_(1) C_(2) C_(3) C_(4) C_(5) C_(6) C_(7) C_(8)
#undef C_
                default: throw std::runtime_error("gemv T");
            }
            if constexpr (RELU2C) k_relu2c<<<(T * N + 255) / 256, 256, 0, s>>>(y, ldy, N, T);
        }
        return;
    }
    const int nbk = K >> 5;
    if (!preq) k_quant_x_q8<<<(unsigned) ((T * nbk + 7) / 8), 256, 0, s>>>(x, ldx, xq, xd, T, K);
    static const bool gemv_ldcs = !std::getenv("NC_GEMV_LDCS") || std::atoi(std::getenv("NC_GEMV_LDCS")) != 0;   // stream the weights past L2
    if (T >= mma_min && T <= 8 && use_mma_s8) {
        if (gemv_ldcs) k_gemv_q8_mma_s8<ACC, RELU2C, true><<<(unsigned) ((N + 15) / 16), 128, 0, s>>>(W.q, W.d, W.ld, xq, xd, y, ldy, N, K, T);
        else k_gemv_q8_mma_s8<ACC, RELU2C, false><<<(unsigned) ((N + 15) / 16), 128, 0, s>>>(W.q, W.d, W.ld, xq, xd, y, ldy, N, K, T);
        return;
    }
    if (T >= mma_min && T <= 8 && !RELU2C && (ldx & 3) == 0) {
        k_gemv_q8_mma<ACC><<<(unsigned) ((N + 15) / 16), 128, 0, s>>>(W.q, W.d, W.ld, x, ldx, y, ldy, N, K, T);
        return;
    }
    auto launch_wpr = [&](auto wpr_tag) {
        constexpr int WPR = decltype(wpr_tag)::value;
        constexpr int WP = (WPR == 1) ? 4 : (WPR == 2 ? 4 : 8);
        constexpr int RPB = WP / WPR;
        const dim3 g((unsigned) ((N + RPB - 1) / RPB)), b(WP * 32);
        switch (T) {
#define C_(n) case n: k_gemv_q8_i8<n, ACC, RELU2C, WP, WPR, true><<<g, b, 0, s>>>(W.q, W.d, W.ld, xq, xd, y, ldy, N, K); break;
            C_(1) C_(2) C_(3) C_(4) C_(5) C_(6) C_(7) C_(8)
#undef C_
            default: throw std::runtime_error("gemv_i8 T");
        }
    };
    if (i8_wpr == 1) launch_wpr(std::integral_constant<int, 1>{});
    else if (i8_wpr == 4) launch_wpr(std::integral_constant<int, 4>{});
    else launch_wpr(std::integral_constant<int, 2>{});
}
static void gemv32(cudaStream_t s, const float* W, int ldw, const float* x, int ldx, float* y, int ldy, int N, int K, int T) {
    if (T > 8) {
        for (int t0 = 0; t0 < T; t0 += 8) gemv32(s, W, ldw, x + (size_t) t0 * ldx, ldx, y + (size_t) t0 * ldy, ldy, N, K, std::min(8, T - t0));
        return;
    }
    static const bool old_g32 = std::getenv("NC_OLD_GEMV") != nullptr && std::atoi(std::getenv("NC_OLD_GEMV")) != 0;
    if (!old_g32 && (K & 3) == 0 && (ldx & 3) == 0) {
        const dim3 g((unsigned) N), b(128);
        switch (T) {
#define C_(n) case n: k_gemv_f32_wpr<n, 4, 4><<<g, b, 0, s>>>(W, ldw, x, ldx, y, ldy, N, K); break;
            C_(1) C_(2) C_(3) C_(4) C_(5) C_(6) C_(7) C_(8)
#undef C_
            default: throw std::runtime_error("gemv32 T");
        }
        return;
    }
    const dim3 g((unsigned) ((N + 7) / 8)), b(256);
    switch (T) {
#define C_(n) case n: k_gemv_f32<n><<<g, b, 0, s>>>(W, ldw, x, ldx, y, ldy, N, K); break;
        C_(1) C_(2) C_(3) C_(4) C_(5) C_(6) C_(7) C_(8)
#undef C_
        default: throw std::runtime_error("gemv32 T");
    }
}
static void gemv16(cudaStream_t s, const __half* W, int ldw, const float* x, int ldx, float* y, int ldy, int N, int K, int T) {
    if (T > 8) {
        for (int t0 = 0; t0 < T; t0 += 8) gemv16(s, W, ldw, x + (size_t) t0 * ldx, ldx, y + (size_t) t0 * ldy, ldy, N, K, std::min(8, T - t0));
        return;
    }
    const dim3 g((unsigned) N), b(128);
    switch (T) {
#define C_(n) case n: k_gemv_f16_wpr<n, 4, 4><<<g, b, 0, s>>>(W, ldw, x, ldx, y, ldy, N, K); break;
        C_(1) C_(2) C_(3) C_(4) C_(5) C_(6) C_(7) C_(8)
#undef C_
        default: throw std::runtime_error("gemv16 T");
    }
}
static void gemv_mx4_i8(cudaStream_t s, const uint8_t* W, const uint8_t* S, const float* x, int ldx, float* y, int ldy,
                        int N, int K, int T, int8_t* xq, float* xd) {
    if (T > 8) {
        for (int t0 = 0; t0 < T; t0 += 8) gemv_mx4_i8(s, W, S, x + (size_t) t0 * ldx, ldx, y + (size_t) t0 * ldy, ldy, N, K, std::min(8, T - t0), xq, xd);
        return;
    }
    const int nbk = K >> 5;
    k_quant_x_q8<<<(unsigned) ((T * nbk + 7) / 8), 256, 0, s>>>(x, ldx, xq, xd, T, K);
    const dim3 g((unsigned) ((N + 3) / 4)), b(128);
    switch (T) {
#define C_(n) case n: k_gemv_mx4_i8<n, 4, 1><<<g, b, 0, s>>>(W, S, K, xq, xd, y, ldy, N); break;
        C_(1) C_(2) C_(3) C_(4) C_(5) C_(6) C_(7) C_(8)
#undef C_
        default: throw std::runtime_error("gemv_mx4_i8 T");
    }
}
static void idx_scores_run(cudaStream_t s, const float* iq, const float* iw, int ldw, float wscale,
                           const __half* ic, float* sc, int ld_sc, KvMap km, int n_last, int T, bool same_sl) {
    static const bool old_idx = std::getenv("NC_OLD_IDX") != nullptr && std::atoi(std::getenv("NC_OLD_IDX")) != 0;
    if (!old_idx && same_sl && (km.bank.end || km.iq8) && T >= 1 && T <= 8) {
        const unsigned nb = (unsigned) ((n_last + 31) / 32);
        if (T == 1) k_idx_scores_dp4a<1><<<nb, 256, 0, s>>>(iq, iw, ldw, wscale, sc, ld_sc, km, n_last, T);
        else if (T <= 2) k_idx_scores_dp4a<2><<<nb, 256, 0, s>>>(iq, iw, ldw, wscale, sc, ld_sc, km, n_last, T);
        else if (T <= 4) k_idx_scores_dp4a<4><<<nb, 256, 0, s>>>(iq, iw, ldw, wscale, sc, ld_sc, km, n_last, T);
        else k_idx_scores_dp4a<8><<<nb, 256, 0, s>>>(iq, iw, ldw, wscale, sc, ld_sc, km, n_last, T);
        return;
    }
    k_idx_scores<<<dim3((unsigned) ((n_last + 7) / 8), (unsigned) T), 256, 0, s>>>(iq, iw, ldw, wscale, ic, sc, ld_sc, km);
}
static void idx_topk_run(Card& c, cudaStream_t s, const float* sc, int ld_sc, int* sel, int pos0, const int* rpos, int n_last, int T) {
    static const bool old_idx = std::getenv("NC_OLD_IDX") != nullptr && std::atoi(std::getenv("NC_OLD_IDX")) != 0;
    static const int mb_min = std::getenv("NC_TOPK_MB_MIN") ? std::atoi(std::getenv("NC_TOPK_MB_MIN")) : 8192;
    static const bool topk_3pass = !std::getenv("NC_TOPK_3PASS") || std::atoi(std::getenv("NC_TOPK_3PASS")) != 0;
    if (!old_idx && n_last >= mb_min && T >= 1 && T <= c.tk_rows && c.tk_hist && (ld_sc & 3) == 0) {
        // Prompt batches already supply many independent rows. Reuse each histogram for more scores.
        const int span = T >= 32 ? 4096 : 1024;
        const int gx = std::max(1, std::min(64, (n_last + span - 1) / span));
        const dim3 g(gx, (unsigned) T);
        if (topk_3pass && n_last >= 32768) {
            k_topk_hist_pass3<11><<<g, 256, 0, s>>>(sc, ld_sc, pos0, rpos, c.tk_state, c.tk_hist, 21);
            k_topk_pick_bin3<11><<<(unsigned) T, 32, 0, s>>>(c.tk_hist, c.tk_state, 21, c.tk_gcnt, c.tk_eqc);
            k_topk_hist_pass3<11><<<g, 256, 0, s>>>(sc, ld_sc, pos0, rpos, c.tk_state, c.tk_hist, 10);
            k_topk_pick_bin3<11><<<(unsigned) T, 32, 0, s>>>(c.tk_hist, c.tk_state, 10, c.tk_gcnt, c.tk_eqc);
            k_topk_hist_pass3<10><<<g, 256, 0, s>>>(sc, ld_sc, pos0, rpos, c.tk_state, c.tk_hist, 0);
            k_topk_pick_bin3<10><<<(unsigned) T, 32, 0, s>>>(c.tk_hist, c.tk_state, 0, c.tk_gcnt, c.tk_eqc);
        } else {
            for (int shift = 24; shift >= 0; shift -= 8) {
                k_topk_hist_pass<<<g, 256, 0, s>>>(sc, ld_sc, pos0, rpos, c.tk_state, c.tk_hist, shift);
                k_topk_pick_bin<<<(unsigned) T, 32, 0, s>>>(c.tk_hist, c.tk_state, shift, c.tk_gcnt, c.tk_eqc);
            }
        }
        k_topk_gather_mb<<<g, 256, 0, s>>>(sc, ld_sc, pos0, rpos, c.tk_state, sel, c.tk_gcnt, c.tk_eq, c.tk_eqc, c.tk_eq_cap);
        k_topk_finalize<<<(unsigned) T, 1024, 0, s>>>(sc, ld_sc, pos0, rpos, c.tk_state, sel, c.tk_gcnt, c.tk_eq, c.tk_eqc, c.tk_eq_cap);
        return;
    }
    k_idx_topk<<<(unsigned) T, 1024, 0, s>>>(sc, ld_sc, sel, pos0, rpos);
}
static void attn_part(int HQ, dim3 g, cudaStream_t s, const float* proj, int ldp, const __half* kc, const __half* vc, const int* sel,
                      KvMap km, float* pm, float* pl, float* po, int nchunk) {
    if (km.bank.sparse) {
        k_sparse_pages<<<dim3(IDX_TOPK/8,g.y),256,0,s>>>(km,sel);
        km.bank.staged=km.bank.sparse;
    }
    static const bool old_attn = std::getenv("NC_OLD_ATTN") != nullptr && std::atoi(std::getenv("NC_OLD_ATTN")) != 0;
    static const bool attn_s8 = std::getenv("NC_ATTN_S8") != nullptr && std::atoi(std::getenv("NC_ATTN_S8")) != 0;
    if (!old_attn && (km.bank.end || km.kq) && HQ <= 16) {
        if (attn_s8) {
            switch (HQ) {
#define C_(n) case n: k_attn_part_mma_s8<n><<<g, 256, 0, s>>>(proj, ldp, sel, km, pm, pl, po, nchunk); break;
                C_(4) C_(5) C_(6) C_(8) C_(16)
#undef C_
                default: throw std::runtime_error("attn_mma_s8 heads per card: " + std::to_string(HQ));
            }
            return;
        }
        switch (HQ) {
#define C_(n) case n: k_attn_part_mma<n><<<g, 256, 0, s>>>(proj, ldp, sel, km, pm, pl, po, nchunk); break;
            C_(4) C_(5) C_(6) C_(8) C_(16)
#undef C_
            default: throw std::runtime_error("attn_mma heads per card: " + std::to_string(HQ));
        }
        return;
    }
    switch (HQ) {
#define C_(n) case n: k_attn_part<n><<<g, 256, 0, s>>>(proj, ldp, kc, vc, sel, km, pm, pl, po, nchunk); break;
        C_(4) C_(5) C_(6) C_(8) C_(16)
#undef C_
        default: throw std::runtime_error("attn heads per card: " + std::to_string(HQ));
    }
}

// runs f<FORMAT>() for a format known at run time
#define NC_FMT(f, CALL) do { switch (f) { \
    case EF_MXFP4: { constexpr int F = EF_MXFP4; CALL; } break; case EF_IQ3XXS: { constexpr int F = EF_IQ3XXS; CALL; } break; \
    case EF_IQ3S: { constexpr int F = EF_IQ3S; CALL; } break; case EF_Q3K: { constexpr int F = EF_Q3K; CALL; } break; \
    case EF_IQ2S: { constexpr int F = EF_IQ2S; CALL; } break; case EF_IQ2XS: { constexpr int F = EF_IQ2XS; CALL; } break; \
    case EF_IQ2XXS: { constexpr int F = EF_IQ2XXS; CALL; } break; case EF_IQ1S: { constexpr int F = EF_IQ1S; CALL; } break; default: { constexpr int F = EF_Q2K; CALL; } } } while (0)

// the decode expert kernels of format F: streamed loads (MXFP4 only) and each expert loaded once for all its picks, both on
// unless NC_EXP_LDCS=0 / NC_EXP_DEDUP=0
template <int F> static void exp_up(cudaStream_t s, bool ldcs, bool dedup, const uint8_t* pool, const int* slot, const int* ids, int T,
                                    const float* latent, int8_t* hq, float* hd) {
    const dim3 g(FF_EXP / 32), b(256);
    if constexpr (F == EF_MXFP4) if (ldcs) {
        if (dedup) k_exp_up<F, true, true><<<g, b, 0, s>>>(pool, slot, ids, T, latent, hq, hd);
        else k_exp_up<F, true, false><<<g, b, 0, s>>>(pool, slot, ids, T, latent, hq, hd);
        return;
    }
    if (dedup) k_exp_up<F, false, true><<<g, b, 0, s>>>(pool, slot, ids, T, latent, hq, hd);
    else k_exp_up<F, false, false><<<g, b, 0, s>>>(pool, slot, ids, T, latent, hq, hd);
}
template <int F> static void exp_down(cudaStream_t s, bool ldcs, bool dedup, const uint8_t* pool, size_t dn_off, const int* slot, const int* ids,
                                      const float* wts, int T, const int8_t* hq, const float* hd, float* part, int ldo, int add = 0) {
    const dim3 g(LATENT / 8), b(128);
    if constexpr (F == EF_MXFP4) if (ldcs) {
        if (dedup) k_exp_down<F, true, true><<<g, b, 0, s>>>(pool, dn_off, slot, ids, wts, T, hq, hd, part, ldo, add);
        else k_exp_down<F, true, false><<<g, b, 0, s>>>(pool, dn_off, slot, ids, wts, T, hq, hd, part, ldo, add);
        return;
    }
    if (dedup) k_exp_down<F, false, true><<<g, b, 0, s>>>(pool, dn_off, slot, ids, wts, T, hq, hd, part, ldo, add);
    else k_exp_down<F, false, false><<<g, b, 0, s>>>(pool, dn_off, slot, ids, wts, T, hq, hd, part, ldo, add);
}

// where a MoE layer's experts are in the file, and how they are stored here
struct ExpSrc {
    ExpLayout lay;
    const uint8_t *up = nullptr, *down = nullptr;
    size_t up_sz = 0, down_sz = 0;   // bytes of one expert's half in the file
    int units = 0;                   // pool units an expert takes (at least lay.units())
    void init(const ModelFile& g, const std::string& prefix) {
        const Weight &u = g.weight(prefix + "ffn_up_exps.weight"), &d = g.weight(prefix + "ffn_down_exps.weight");
        if (u.dim[0] != LATENT || u.dim[1] != FF_EXP || u.dim[2] != N_EXPERT || d.dim[0] != FF_EXP || d.dim[1] != LATENT || d.dim[2] != N_EXPERT)
            throw std::runtime_error(prefix + "ffn_*_exps: unexpected shape");
        lay.up = exp_fmt_of(u.packing, u.name); lay.down = exp_fmt_of(d.packing, d.name);
        static const bool use_mx4c = !std::getenv("NC_MX4C") || std::atoi(std::getenv("NC_MX4C")) != 0;
        lay.mx4c_down = use_mx4c && (lay.down == EF_MXFP4);
        units = lay.units();
        up = u.data; down = d.data; up_sz = u.size / N_EXPERT; down_sz = d.size / N_EXPERT;
    }
    void repack(int e, uint8_t* dst) const {
        repack_half(lay.up, up + (size_t) e * up_sz, dst);
        if (lay.mx4c_down) repack_down_mx4c256_gguf(down + (size_t) e * down_sz, dst + lay.dn_off());
        else               repack_half(lay.down, down + (size_t) e * down_sz, dst + lay.dn_off());
    }
};

// ---------------------------------------------------------------------------------------------------------------- engine
class Engine {
public:
    explicit Engine(const Opts& o) : o_(o), g_(o.gguf) {}
    ~Engine() { stop_cpu(); }
    void load();
    // run T rows (T <= MAXT) of one sequence at pos0..pos0+T-1; logits of every row land in h_logits_ (host)
    void forward(const int* tok, int T, int pos0);
    const float* logits(int t) const { return h_logits_ + (size_t) t * N_VOCAB; }
    int pos() const { return pos_; }
    void reset() { reset_state(); pos_ = 0; }
    // keep the first k rows of the last forward (drop the rejected drafts): the recurrent state and the position roll back
    void keep(int k) { if (k < 1 || k > last_T_) throw std::runtime_error("keep"); gdp_row_ = k - 1; pos_ = last_pos0_ + k; hb_last_ = k - 1; }
    bool has_mtp() const { return mtp_.on; }
    // MTP over T rows: (trunk hidden of hb row hrow + j, toks[j]) at MTP positions pos0 + j.  With k > 0, drafts k tokens
    // from the last row (chained), returned in drafts.  The hb rows are the trunk hidden states of the last forward.
    void mtp_step(const int* toks, int T, int pos0, int hrow, int k, int* drafts);
    int hb_last() const { return hb_last_; }
    void set_sampling(float temp, float min_p, uint64_t seed) { sp_temp_ = temp; sp_min_p_ = min_p; sp_seed_ = seed; }
    double t_mtp = 0;
    void save_profile(const std::string& path);
    double t_cpu = 0, t_enqueue = 0, t_forward = 0;
    long n_cpu_jobs = 0, n_fwd = 0, n_fwd_rows = 0;
    long cpu_experts() const { return cpu_ ? cpu_->n_experts : 0; }
    long fetched() const { return n_fetch_; }
    long missing() const { return n_miss_; }
    double cpu_t_up() const { return cpu_ ? cpu_->t_up : 0.0; }
    double cpu_t_down() const { return cpu_ ? cpu_->t_down : 0.0; }
    double cpu_t_bar() const { return cpu_ ? cpu_->t_bar : 0.0; }
    double cpu_t_wait() const { return cpu_ ? cpu_->t_wait : 0.0; }
    // batched prompt rows (T <= pf_T()) at pos0..: only the last row's logits (logits(0)); state as after forward + keep
    void prefill(const int* tok, int T, int pos0);
    // MTP over the rows of the last prefill: next_toks[j] = token at row j + 1, j < Tm
    void mtp_prefill(const int* next_toks, int Tm, int pos0);
    int pf_T() const { return o_.pf_T; }
    double t_prefill = 0, t_pf_restore = 0, t_adapt = 0; long n_prefill_rows = 0, n_swaps = 0;
    void pf_end();   // give the borrowed expert slots back (forward() does it itself)
    // pictures (--mmproj): the vision tower runs in one card's prompt scratch when a picture arrives (no VRAM kept for
    // it); its rows go to a pinned host arena that the token embedding reads for negative token ids.  A negative id is
    // a picture row's pseudo id (unique per picture content and row); vis_lookup maps it to its arena row.
    void vis_open(const std::string& mmproj, int card, int cache_mib);
    bool has_vis() const { return (bool) vis_; }
    nc::Vision& vis() { return *vis_; }
    size_t vis_room() const;
    void vis_encode(const nc::Picture& p, nc::PictureSize as, nc::VisOut& out);
    float* vis_arena() { return vis_arena_; }
    int vis_arena_rows() const { return vis_cap_; }
    std::function<int(int)> vis_lookup;
    double t_vision = 0; long n_pictures = 0;
    // --parallel: slots (conversations).  Rows of several slots in one forward (rpos / rslot per row, seg[t] = the slot
    // whose committed state row t starts from, else -1); commit(rows, slots) makes the state after those rows the
    // slots' committed states; pages(s) is the slot's logical-to-physical page list.
    int slots() const { return S_; }
    int page_count() const { return o_.bank_hot ? S_*mp_ : mp_; }
    std::string placement() const {   // where the experts sit, for the server's /status
        std::string v;
        for (int n : placed_) v += (v.empty() ? "" : ",") + std::to_string(n);
        return " experts=" + std::to_string(28 * N_EXPERT) + " experts_vram=" + v + " experts_ram_mib=" + std::to_string((hpool_n_ * (size_t) UNIT) >> 20);
    }
    void bank_resize(int pages);
    void bank_test(uint8_t*,size_t);
    void set_pages(int s, const std::vector<int>& pages);
    void slot_reset(int s);
    void forward_rows(const int* tok, int T, const int* rpos, const int* rslot, const int* seg,
                      const RowSmp* rsmp = nullptr, int* gtoks = nullptr, int* gbad = nullptr);
    void commit(const int* rows, const int* slots, int n);
    void hb_save(int s, int row0, int n);   // trunk hidden rows of the last forward -> the slot's MTP input rows
    void prefill_slot(const int* tok, int T, int pos0, int s) { pf_slot_ = s; prefill(tok, T, pos0); pf_slot_ = -1; }
    void mtp_prefill_slot(const int* next_toks, int Tm, int pos0, int s) { pf_slot_ = s; mtp_prefill(next_toks, Tm, pos0); pf_slot_ = -1; }
    struct MtpReq { int slot, hrow, T; const int* toks; int pos0, k; float temp, min_p; uint64_t seed; int* drafts; };
    // after draft j of request i (its token is in drafts[j] at the end), with the probability the head gave it: draft another?
    using MtpMore = std::function<bool(int i, int j, float p)>;
    // a slot's conversation as host blobs (parking in RAM, prompt-end checkpoints): the recurrent state + MTP input rows
    // (state_bytes, every card), and K/V pages (kv_page_bytes each, card 0's copy: the cards hold the same K/V).
    // dst / src must be pinned (cudaHostAllocMapped) host memory.  All synchronous.
    size_t state_bytes() const;
    size_t kv_page_bytes() const;
    void state_save(int s, uint8_t* dst);
    void state_load(int s, const uint8_t* src);
    // n pages; the blob's arrays are nb pages apart (nb >= n, default n)
    void kv_save(const int* pages, int n, uint8_t* dst, int nb = 0);
    void kv_load(const int* pages, int n, const uint8_t* src, int nb = 0);
    void mtp_rows(MtpReq* r, int n, const MtpMore& more = nullptr);   // k = the most drafts; with more, k comes back as the number made

private:
    void load_card(Card& c);
    void load_mtp(Card& c);
    static constexpr size_t MTP_BYTES = 1900u << 20;   // the drafter on its card without K/V: 512 experts and its head (measured: 1,824 MiB)
    bool mtp_fits(Card& c);
    size_t room(Card& c);
    void fit_prompt();
    void open_pool(Card& c);
    void mtp_forward(int T, KvMap km, int maxn, const float* hsrc, int ldh);
    void forward_impl(const int* tok, int T, int pos0, bool rows, int maxn,
                      const RowSmp* rsmp = nullptr, int* gtoks = nullptr, int* gbad = nullptr);
    void self_check_mx4c();
    void sync_pt();
    KvMap kvm(const Card& c, int slot, int pos0, const int* meta, const Layer& L) const {
        KvMap k; k.pt = c.pt; k.mp = mp_; k.slot = slot; k.pos0 = pos0;
        k.rpos = meta; k.rslot = meta ? meta + MAXT : nullptr;
        k.kq = L.kq; k.vq = L.vq; k.iq8 = L.iq8; k.kd = L.kd; k.vd = L.vd; k.idd = L.idd;
        k.bank=c.bank; k.bank.layer=L.bank_layer;
        return k;
    }
    void alloc_kv(Card& c, Layer& L) {
        if (o_.bank_hot) { L.bank_layer=c.bank.layers++; return; }
        const size_t n = (size_t) o_.ctx;
        if (o_.kv_q8) {
            L.kq = c.alloc<int8_t>(n * MQA_D); L.vq = c.alloc<int8_t>(n * MQA_D); L.iq8 = c.alloc<int8_t>(n * IDX_D);
            L.kd = c.alloc<__half>(n * MQA_D / 32); L.vd = c.alloc<__half>(n * MQA_D / 32); L.idd = c.alloc<__half>(n * IDX_D / 32);
        } else {
            L.kc = c.alloc<__half>(n * MQA_D); L.vc = c.alloc<__half>(n * MQA_D); L.ic = c.alloc<__half>(n * IDX_D);
        }
    }
    int S_ = 1, mp_ = 0, pf_slot_ = -1;
    std::vector<int> pt_; bool pt_dirty_ = true;
    int* h_meta_ = nullptr;   // pinned staging of the row metadata (5 x MAXT) and the MTP steps' ((MAXT + 1) x 2 x MAXT)
    void assign_experts();
    void reset_state();
    void start_cpu();
    void stop_cpu();
    void cpu_loop();
    void pf_setup(Card& c);
    size_t pf_layout(Card& c, size_t max_proj, uint8_t* base);
    int pf_low(Card& c, int T);             // the first slot the scratch of a T-row chunk takes
    void pf_fit(int T);                     // borrow the slots for a chunk of T rows
    void pf_claim();                        // no copy may still be on its way into a slot that is about to be borrowed
    bool pf_taken(const Card& c, int il, int sl) const { return sl >= 0 && sl + xs_[il].units > c.pf.low; }
    std::vector<int> bc_;                   // [layer * 512 + e]: an expert in a borrowable slot keeps a pinned copy here (host pool unit), else -1
    // the prompt pass's routed experts of MoE layer il run on the int8 tensor-core kernel: MXFP4 layers only (NC_PF_BF16_MOE=1: never)
    bool pf_s8(int il) const {
        static const bool bf16 = std::getenv("NC_PF_BF16_MOE") && std::atoi(std::getenv("NC_PF_BF16_MOE")) != 0;
        return !bf16 && xs_[il].lay.up == EF_MXFP4 && xs_[il].lay.down == EF_MXFP4;
    }
    bool pf_dirty_ = false, pf_tables_dirty_ = false;
    // after a prompt the borrowed slots' bytes go back in the background; meanwhile their experts are host experts (the
    // CPU computes them from their pinned copies).  pf_restore_poll(wait) flips them back once the copies are done.
    bool pf_restoring_ = false;
    struct PfFlip { int g, il, e, sl; };
    std::vector<PfFlip> pf_flips_;
    void pf_restore_poll(bool wait);
    void pf_send_back(Card& c, size_t bytes);
    void pf_restore_pump();   // the next piece of each card's restore: sent after a forward's own uploads, done while it runs
    void pf_tables();
    // adaptive expert cache (decode): hot host experts swap into the coldest VRAM slots every ad_every_ forwards
    void adapt(bool drain=false);
    int bank_pages_=0;
    void bank_transfer(const int*,int,uint8_t*,int,bool);
    void adapt_init();
    int ad_every_ = 0, ad_swaps_ = 16, ad_tick_ = 0;
    float ad_decay_ = 0.98f, ad_gain_ = 2.f;
    int ad_extra_ = 0, ad_inflight_ = 32;
    std::vector<float> ad_score_; std::vector<uint32_t> ad_cnt_;
    std::vector<uint8_t> ad_busy_;   // [layer * 512 + e]: in a swap in flight
    std::vector<std::vector<int>> ad_hfree_;   // free host pool slots per expert size
    int ad_cls_[N_LAYER] = {};                 // a layer's index in ad_hfree_: only experts of one size swap places
    int adapt_spares(int base, int n);         // lays out about n spare host slots from unit `base` on; returns their units
    struct AdJob { int g, hl, he, hs, vl, ve, vs, hf, stage; cudaEvent_t ev; };
    std::vector<AdJob> ad_jobs_;
    std::vector<cudaStream_t> ad_st_;
    std::vector<std::vector<cudaEvent_t>> ad_evfree_;   // per card
    std::vector<cudaEvent_t> pf_evs_; std::vector<const char*> pf_lab_;
    void pf_assign();
    void hgemm(Card& c, const Mat& W, const __half* X, int ldx, float* Y, int ldy, int N, int K, int T, bool acc);
    void hgemm_f16(Card& c, const __half* W, int N, int K, const __half* X, int ldx, float* Y, int ldy, int T);
    void sgemm(Card& c, const float* W, int N, int K, const float* X, int ldx, float* Y, int ldy, int T);
    void pf_exchange(int T, int W, bool A);
    __half* pxh_ = nullptr; uint32_t* pxflag_ = nullptr; size_t pxcap_ = 0; uint32_t pepoch_ = 0;
    // the pipelined prompt exchange (host sums): flags [2 slots][MAX_CARDS + 1][XBLK_MAX], a job ring for the CPU driver
    static constexpr int XBLK_MAX = 128, XQN = 1024;
    bool xcpu_ = true, xq8_ = false, xdma_ = false; int xrows_ = 256, xper_ = 32, xng_ = 32;   // xper_: put CTAs
    uint32_t* xpf_ = nullptr;
    struct XJob { uint32_t ep; int W, T, slot, nblk, rows; };
    XJob xq_[XQN];
    std::atomic<uint32_t> xq_head_{0}, xq_tail_{0};
    void xrun(const XJob& j);
    // a prompt's routed experts that would have to be sent to a card but have few rows: the CPU computes them meanwhile
    struct PcExp { int e; const uint8_t* src; int n; };
    struct PcJob { int il = 0, T = 0; std::vector<PcExp> ex; } pcj_;
    std::atomic<uint32_t> pc_req_{0}, pc_ack_{0};
    std::vector<int> pc_row_; std::vector<float> pc_wt_;
    bool pc_on_ = false;
    double pc_bw_[MAX_CARDS] = {};                       // bytes per second to each card, measured at start
    double pc_exp_ = 60e-6, pc_pick_ = 6e-6, pc_k_ = 1;  // seconds per expert and per pick, and the measured / expected ratio
    double pc_secs_ = 0;                                 // the last job's time
    // One card: it fetches some experts itself while the CPU computes the others of a step (fetch_pick).  With more cards the CPU has less to do, and the
    // time this costs every layer was more than it saved.
    bool fetch_on() const { static const bool on = !std::getenv("NC_FETCH") || std::atoi(std::getenv("NC_FETCH")) != 0; return on && G_ == 1; }
    bool fetch_ = false;
    std::vector<uint8_t> hs_dirty_ = std::vector<uint8_t>((size_t) N_LAYER, 1);   // layers whose hslot the cards do not have yet
    std::atomic<int> cpu_ns_[N_LAYER] = {};                                       // the CPU's time for one expert, a moving average
    long n_fetch_ = 0, n_miss_ = 0;
    FetchCost fetch_cost(int il) const;
    // the layers marked in `on` of a table [layer][expert] go to a card, each on its own: a copy of 64 KB or more from normal memory would stop the card
    template<class Get> void send_table(Card& c, int* dst, const std::vector<uint8_t>& on, Get&& of) {
        CK(cudaSetDevice(c.dev));
        for (int il = 0; il < N_LAYER; ++il) if (on[(size_t) il] && ffn_of(il) == FFN_MOE)
            CK(cudaMemcpyAsync(dst + (size_t) il * N_EXPERT, of((size_t) il).data(), sizeof(int) * N_EXPERT, cudaMemcpyHostToDevice, c.st));
    }
    static constexpr int FETCH_FIRST = 100000, FETCH_BUSY = 380000, FETCH_BLOCKS = 8;   // ns on top of the first expert, ns of the card's own work beside the CPU (measured on RTX 3060s), blocks of k_fetch
    // One card: the layer's shared expert needs the mixer's output only: it runs while the CPU still computes routed experts, and their sum joins after it
    bool late_sum() const { static const bool on = !std::getenv("NC_LATE") || std::atoi(std::getenv("NC_LATE")) != 0; return on && G_ == 1 && o_.dump_layers.empty(); }
    std::vector<float> pc_min_;                          // per MoE layer: the smallest share of the rows an expert had that was sent to a card
    int pc_lastT_ = 0;
    void pf_cpu_run();
    std::vector<int> xw_;
    Opts o_;
    ModelFile g_;
    std::vector<Card> cards_;
    int G_ = 0;
    int pos_ = 0;
    // host mapped exchange
    float* xbuf_ = nullptr; uint32_t* xflag_ = nullptr; int xcap_ = 0;
    int* r_ids_ = nullptr; float* r_wts_ = nullptr; float* r_lat_ = nullptr; uint32_t* r_flag_ = nullptr;
    uint32_t epoch_ = 0;
    GsmpHost* gs_host_ = nullptr;
    uint32_t gs_ep_ = 0;
    float* h_logits_ = nullptr;
    float* h_emb_ = nullptr;
    ExpSrc xs_[N_LAYER];
    int max_units_ = 0; int64_t all_units_ = 0;        // the largest expert and all of them together, in pool units
    uint8_t* hpool_ = nullptr; size_t hpool_n_ = 0;   // pinned host experts (repacked); hpool_n_ in units
    std::vector<int> placed_;                         // experts per card (the adaptive cache swaps one for one, so these stay)
    uint16_t* h_tok_ = nullptr;                        // pinned copy of token_embd (BF16 rows)
    std::unique_ptr<nc::Vision> vis_;
    int vis_card_ = 0, vis_cap_ = 0;
    float* vis_arena_ = nullptr;                       // pinned, mapped: picture rows (N_EMBD floats each)
    std::vector<int> vis_xl_;
    const int* vis_ids(const int* ids, int n);         // ids with picture pseudo ids turned into -1 - arena row
    bool dump_first_ = true;
    int gdp_row_ = 0, hb_last_ = -1, last_T_ = 0, last_pos0_ = 0;
    float sp_temp_ = 0.f, sp_min_p_ = 0.f; uint64_t sp_seed_ = 0;
    std::unique_ptr<ModelFile> mg_;   // the MTP GGUF
    struct Mtp {
        bool on = false;
        float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
        Mat eh;
        Layer L;
        uint8_t* pool = nullptr; ExpLayout lay;
        float *ehin = nullptr, *x = nullptr, *res = nullptr, *out = nullptr, *hout = nullptr, *lat = nullptr, *dlog = nullptr;
        float* hb = nullptr;   // trunk hidden rows of the last forward [MAXT][3072]
        float* hbs = nullptr;  // --parallel: each slot's trunk hidden rows [slots][MAXT][3072]
        float *hg = nullptr, *hg2 = nullptr;   // gathered input hidden rows
        int* rmeta = nullptr;  // MTP rows' rpos | rslot per step
        int *tok = nullptr, *dtok = nullptr;
        float* p = nullptr;    // [MAXT]: the probabilities of the picks of one step
        float* h_p = nullptr;  // their pinned copy
        int* bad = nullptr;    // [MAXT][MAXT]: 1 where a draft pick found no finite score (k_draft_pick's fallback)
        uint8_t *few_w = nullptr, *few_s = nullptr;
        bool few_ok = false;
        float* gs_esum = nullptr;
        int *gs_dst_idx = nullptr, *h_dst_idx = nullptr;
    } mtp_;
    long n_bad_drafts_ = 0;    // draft picks with no finite score since the start (logged, never fatal)
    // NC_PROF=1: card 0's time per kernel label (events between consecutive launches)
    bool prof_ = std::getenv("NC_PROF") != nullptr;
    int prof_card_ = std::getenv("NC_PROF_CARD") ? std::atoi(std::getenv("NC_PROF_CARD")) : 0;
    std::vector<cudaEvent_t> ev_; std::vector<std::string> ev_lab_; int n_ev_ = 0;
public:
    std::map<std::string, double> prof_ms_; std::map<std::string, long> prof_n_;
private:
    void mark(Card& c, const char* lab) {
        static const bool sm = std::getenv("NC_SYNC_MARK") != nullptr;   // debugging: find the kernel that faults
        if (sm) {
            const cudaError_t er = cudaStreamSynchronize(c.st);
            if (er != cudaSuccess) { std::fprintf(stderr, "FAULT at mark %s card %d: %s\n", lab, c.idx, cudaGetErrorString(er)); std::fflush(stderr); std::_Exit(3); }
        }
        if (!prof_ || c.idx != prof_card_) return;
        if (n_ev_ >= (int) ev_.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); ev_.push_back(e); ev_lab_.push_back(""); }
        CK(cudaEventRecord(ev_[(size_t) n_ev_], c.st)); ev_lab_[(size_t) n_ev_] = lab; ++n_ev_;
    }
    // CPU experts
    std::unique_ptr<CpuExperts> cpu_;
    std::thread cpu_th_;
    std::atomic<bool> cpu_quit_{false};
    struct CpuWork { int layer; uint32_t epoch; int T; FetchCost f; };
    std::vector<CpuWork> cpu_q_;
    std::atomic<int> cpu_q_n_{0}, cpu_q_done_{0};
    std::atomic<uint32_t> cpu_gen_{0};
    std::vector<std::vector<uint32_t>> hits_;   // [layer][512]
    std::vector<float> cpu_out_;
};

void Engine::load() {
    // geometry checks against the file
    if (g_.text("general.architecture") != "nemochonk") throw std::runtime_error("not a nemochonk GGUF");
    if (g_.whole("nemochonk.embedding_length") != N_EMBD || g_.whole("nemochonk.block_count") != N_LAYER)
        throw std::runtime_error("unexpected nemochonk geometry");
    G_ = (int) o_.cards.size();
    if (G_ < 1 || G_ > MAX_CARDS) throw std::runtime_error("1..4 cards");
    cards_.resize((size_t) G_);
    const double t0 = now_s();
    o_.ctx = (o_.ctx + KV_PAGE - 1) / KV_PAGE * KV_PAGE;
    S_ = o_.serve ? std::max(1, o_.parallel) : 1;
    if (S_ > MAXT) throw std::runtime_error("--parallel above " + std::to_string(MAXT));
    mp_ = o_.ctx / KV_PAGE;
    if (o_.bank_hot && (!o_.kv_q8 || !o_.mqa_split || S_<=1 || o_.pf_T<=0 || o_.bank_hot<0 ||
                        o_.bank_hot%KV_PAGE || o_.bank_hot>S_*o_.ctx || o_.ctx>262144))
        throw std::runtime_error("--bank-hot requires q8 split MQA, paged serving, prefill, and a multiple of 64 within the pool");
    pt_.assign((size_t) S_ * mp_, 0);
    if (S_ == 1) for (int i = 0; i < mp_; ++i) pt_[(size_t) i] = i;   // one sequence: pages in order
    CK(cudaSetDevice(o_.cards[0]));
    CK(cudaHostAlloc((void**) &h_meta_, sizeof(int) * (size_t) (5 * MAXT + (MAXT + 1) * 2 * MAXT), cudaHostAllocPortable));
    // host-mapped exchange and routing buffers
    xcap_ = MAXT * XW_A;
    CK(cudaSetDevice(o_.cards[0]));
    CK(cudaHostAlloc((void**) &xbuf_, sizeof(float) * (size_t) NSLOT * (MAX_CARDS + 1) * xcap_, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &xflag_, sizeof(uint32_t) * NSLOT * (MAX_CARDS + 1), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &r_ids_, sizeof(int) * MAXT * N_USED, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &r_wts_, sizeof(float) * MAXT * N_USED, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &r_lat_, sizeof(float) * MAXT * LATENT, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &r_flag_, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &h_logits_, sizeof(float) * (size_t) MAXT * N_VOCAB, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &h_emb_, sizeof(float) * (size_t) MAXT * N_EMBD, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &gs_host_, sizeof(GsmpHost), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(gs_host_, 0, sizeof(GsmpHost));
    std::memset(xflag_, 0, sizeof(uint32_t) * NSLOT * (MAX_CARDS + 1));
    *r_flag_ = 0;
    if (!o_.mtp.empty()) {
        mg_.reset(new ModelFile(o_.mtp));
        if (mg_->text("general.architecture") != "nemochonk" || mg_->whole("nemochonk.nextn_predict_layers") != 1)
            throw std::runtime_error("not a nemochonk MTP GGUF");
    }
    for (int il = 0; il < N_LAYER; ++il) if (ffn_of(il) == FFN_MOE) {
        xs_[il].init(g_, "blk." + std::to_string(il) + ".");
        max_units_ = std::max(max_units_, xs_[il].units);
    }
    for (bool again = true; again;) {   // sizes within 3% of each other become one, so more layers can swap experts
        again = false;
        for (ExpSrc& a : xs_) for (const ExpSrc& b : xs_) if (a.units < b.units && a.units * 100 >= b.units * 97) { a.units = b.units; again = true; }
    }
    for (const ExpSrc& a : xs_) all_units_ += (int64_t) N_EXPERT * a.units;
    for (int i = 0; i < G_; ++i) {
        cards_[(size_t) i].dev = o_.cards[(size_t) i];
        cards_[(size_t) i].idx = i;
        load_card(cards_[(size_t) i]);
        cards_[(size_t) i].bank.hot_pages = o_.bank_hot / KV_PAGE;
    }
    fit_prompt();
    for (Card& c : cards_) open_pool(c);
    if (o_.bank_hot) for (auto& c: cards_) {
        c.bank.end=c.pool+(size_t)c.pf.borrow0*UNIT;
        c.mirror_slots=(int)((c.bank.bytes(page_count())+UNIT-1)/UNIT)+max_units_;   // the lowest expert may reach below the banks
        if (c.mirror_slots>=c.pf.borrow0) throw std::runtime_error("not enough VRAM on card "+std::to_string(c.idx)+" for "+std::to_string(S_)+" chats of "+std::to_string(o_.ctx)+" tokens: use --share-context, fewer chats (--parallel) or a smaller --ctx");
    }
    assign_experts();
    if (o_.pf_T > 0) pf_assign();
    adapt_init();
    {
        const HostMat te = hm(g_, "token_embd.weight");
        if (te.cols != N_EMBD || te.rows != N_VOCAB) throw std::runtime_error("token_embd: expected 3072 x 262144");
        const size_t nb = (size_t) N_VOCAB * N_EMBD * 2;
        CK(cudaHostAlloc((void**) &h_tok_, nb, cudaHostAllocPortable | cudaHostAllocMapped));
        if (te.type == GGUF_BF16) std::memcpy(h_tok_, te.p, nb);
        else {
#pragma omp parallel for schedule(static)
            for (int r = 0; r < N_VOCAB; ++r) {
                float f[N_EMBD]; row_f32(te, r, 0, N_EMBD, f);
                for (int i = 0; i < N_EMBD; ++i) h_tok_[(size_t) r * N_EMBD + i] = f32_bf16(f[i]);
            }
        }
    }
    g_.let_go();   // every weight now lives on a card or in the pinned pools: let the page cache go
    if (mg_) mg_->let_go();
    reset_state();
    if (o_.bank_hot) for (auto& c: cards_) {
        CK(cudaSetDevice(c.dev));
        const size_t sz=(size_t)(page_count()-c.bank.hot_pages)*c.bank.layers*sizeof(ValueBlock);
        if (sz) CK(cudaHostAlloc((void**)&c.bank.spill,sz,cudaHostAllocPortable|cudaHostAllocMapped));
        std::fprintf(stderr,"INFO card %d: %d hot pages, %.1f GiB overflow, %d slots available to KV\n",
            c.idx,c.bank.hot_pages,sz/(double)(1u<<30),c.mirror_slots/max_units_);
    }
    start_cpu();
    self_check_mx4c();
    std::fprintf(stderr, "INFO loaded %d cards in %.1f s\n", G_, now_s() - t0);
    for (auto& c : cards_) {
        size_t fr, tot; CK(cudaSetDevice(c.dev)); CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "INFO card %d (cuda %d): heads gdp %d mqa %d, %d expert slots, %.0f MiB free\n", c.idx, c.dev, c.HL, c.HQL,
                     c.n_slots / max_units_, fr / 1048576.0);
    }
}

void Engine::load_card(Card& c) {
    CK(cudaSetDevice(c.dev));
    CK(cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking));
    {   // the codebook tables of the experts' kernels
        uint32_t t[N_GRID]; grid_words(t);
        uint32_t* d = nullptr;
        CK(cudaMalloc(&d, sizeof t)); CK(cudaMemcpy(d, t, sizeof t, cudaMemcpyHostToDevice));
        k_init_grid<<<1, 256, 0, c.st>>>(d);
        CK(cudaStreamSynchronize(c.st)); CK(cudaFree(d));
    }
    const int g = c.idx, G = G_;
    c.h0 = split_begin(GDP_H, G, g); c.HL = split_len(GDP_H, G, g);
    // MQA q heads: 16 over G cards, more on the first cards (6/5/5 for 3)
    c.q0 = split_begin(MQA_H, G, g); c.HQL = split_len(MQA_H, G, g);
    if (!o_.mqa_split) {
        c.q0 = 0; c.HQL = 0;
        for (int il = 0; il < N_LAYER; ++il) if (mixer_of(il) == MIX_MQA && mqa_owner(il, G) == g) c.HQL += MQA_H;   // for the log
    }
    // dense FFN rows and shared expert rows in multiples of 32 (the gemv K of the down matrices)
    auto split32 = [&](int n, int part, int& r0, int& len) {
        const int blocks = n / 32;
        r0 = split_begin(blocks, G, part) * 32; len = split_len(blocks, G, part) * 32;
    };
    split32(FF_DENSE, g, c.ff0, c.ffn_rows);
    int sh0, shn; split32(FF_SHARED, g, sh0, shn);
    int lu0, lun; split32(N_EMBD, g, lu0, lun);
    c.out_r0 = split_begin(N_VOCAB / 32, G, g) * 32; c.out_rows = split_len(N_VOCAB / 32, G, g) * 32;
    c.L.resize(N_LAYER);
    size_t max_proj = 0;
    for (int il = 0; il < N_LAYER; ++il) {
        Layer& L = c.L[(size_t) il];
        const std::string p = "blk." + std::to_string(il) + ".";
        L.mix = mixer_of(il); L.ffn = ffn_of(il);
        L.attn_norm = c.up_vec(f32_vec(g_, p + "attn_norm.weight"));
        L.hc_attn_read = c.up_vec(f32_vec(g_, p + "hc_attn_read.weight"));
        L.hc_attn_mix = c.up_vec(f32_vec(g_, p + "hc_attn_mix.weight"));
        L.hc_attn_write = c.up_vec(f32_vec(g_, p + "hc_attn_write.weight"));
        if (L.mix == MIX_GDP) {
            const HostMat wq = hm(g_, p + "attn_q.weight"), wk = hm(g_, p + "attn_k.weight"), wv = hm(g_, p + "attn_v.weight"),
                          wg = hm(g_, p + "attn_gate.weight"), wb = hm(g_, p + "ssm_beta.weight"), wa = hm(g_, p + "ssm_alpha.weight"),
                          wo = hm(g_, p + "attn_output.weight");
            std::vector<int64_t> rq, rk, rv, rg, rb, ra;
            std::vector<int> chan;   // global conv channels in this card's order
            for (int h = c.h0; h < c.h0 + c.HL; ++h) for (int i = 0; i < GDP_D; ++i) { rq.push_back(h * GDP_D + i); chan.push_back(h * GDP_D + i); }
            for (int s = 0; s < GDP_R; ++s) for (int h = c.h0; h < c.h0 + c.HL; ++h) for (int i = 0; i < GDP_D; ++i) {
                rk.push_back(s * GDP_H * GDP_D + h * GDP_D + i); chan.push_back(GDP_H * GDP_D + s * GDP_H * GDP_D + h * GDP_D + i);
            }
            for (int s = 0; s < GDP_R; ++s) for (int h = c.h0; h < c.h0 + c.HL; ++h) for (int i = 0; i < GDP_V; ++i) {
                rv.push_back(s * GDP_H * GDP_V + h * GDP_V + i);
                chan.push_back(GDP_H * GDP_D * (1 + GDP_R) + s * GDP_H * GDP_V + h * GDP_V + i);
            }
            for (int h = c.h0; h < c.h0 + c.HL; ++h) for (int i = 0; i < GDP_V; ++i) rg.push_back(h * GDP_V + i);
            for (int s = 0; s < GDP_R; ++s) for (int h = c.h0; h < c.h0 + c.HL; ++h) rb.push_back(s * GDP_H + h);
            for (int h = c.h0; h < c.h0 + c.HL; ++h) ra.push_back(h);
            L.gproj = c.up_dense({{wq, rq, 0, N_EMBD}, {wk, rk, 0, N_EMBD}, {wv, rv, 0, N_EMBD}, {wg, rg, 0, N_EMBD}, {wb, rb, 0, N_EMBD}, {wa, ra, 0, N_EMBD}}, N_EMBD, o_.q8);
            L.gproj_rows = (int) L.gproj.rows;
            max_proj = std::max(max_proj, (size_t) L.gproj_rows);
            const std::vector<float> cw = f32_vec(g_, p + "ssm_conv1d.weight");   // [16896][4]
            std::vector<float> cwl(chan.size() * 4);
            for (size_t k = 0; k < chan.size(); ++k) for (int j = 0; j < 4; ++j) cwl[k * 4 + j] = cw[(size_t) chan[k] * 4 + j];
            L.conv_w = c.up_vec(cwl);
            const std::vector<float> a = f32_vec(g_, p + "ssm_a.weight"), dt = f32_vec(g_, p + "ssm_dt.bias"), nw = f32_vec(g_, p + "ssm_norm.weight");
            L.ssm_a = c.up_vec(std::vector<float>(a.begin() + c.h0, a.begin() + c.h0 + c.HL));
            L.dt_b = c.up_vec(std::vector<float>(dt.begin() + c.h0, dt.begin() + c.h0 + c.HL));
            L.ssm_norm = c.up_vec(std::vector<float>(nw.begin() + c.h0 * GDP_V, nw.begin() + (c.h0 + c.HL) * GDP_V));
            L.gwo = c.up_dense({{wo, range_rows(0, N_EMBD), (int64_t) c.h0 * GDP_V, (int64_t) c.HL * GDP_V}}, c.HL * GDP_V, o_.q8);
            const int CHL = (int) chan.size();
            L.conv_hist = c.alloc<float>((size_t) MAXT * 3 * CHL);
            L.state_hist = c.alloc<float>((size_t) MAXT * c.HL * GDP_D * GDP_V);
            if (S_ > 1) {
                L.sconv = c.alloc<float>((size_t) S_ * 3 * CHL);
                L.sstate = c.alloc<float>((size_t) S_ * c.HL * GDP_D * GDP_V);
                CK(cudaMemset(L.sconv, 0, sizeof(float) * (size_t) S_ * 3 * CHL));
                CK(cudaMemset(L.sstate, 0, sizeof(float) * (size_t) S_ * c.HL * GDP_D * GDP_V));
            }
        } else if ((L.owner = o_.mqa_split ? -2 : mqa_owner(il, G)) == c.idx || L.owner == -2) {
            const int qh0 = L.owner == -2 ? c.q0 : 0;
            L.mq_h = L.owner == -2 ? c.HQL : MQA_H;
            const HostMat wq = hm(g_, p + "attn_q.weight"), wk = hm(g_, p + "attn_k.weight"), wv = hm(g_, p + "attn_v.weight"),
                          ik = hm(g_, p + "indexer.attn_k.weight"), iqb = hm(g_, p + "indexer.attn_q_b.weight"),
                          wo = hm(g_, p + "attn_output.weight");
            L.mproj = c.up_dense({{wq, range_rows((int64_t) qh0 * MQA_D, (int64_t) L.mq_h * MQA_D), 0, N_EMBD}, {wk, range_rows(0, MQA_D), 0, N_EMBD},
                                  {wv, range_rows(0, MQA_D), 0, N_EMBD}, {ik, range_rows(0, IDX_D), 0, N_EMBD}}, N_EMBD, o_.q8);
            L.mproj_rows = (int) L.mproj.rows;
            max_proj = std::max(max_proj, (size_t) L.mproj_rows);
            L.iqb = c.up_dense({{iqb, range_rows(0, IDX_H * IDX_D), 0, N_EMBD}}, N_EMBD, o_.q8);
            L.ik_w = c.up_vec(f32_vec(g_, p + "indexer.k_norm.weight")); L.ik_b = c.up_vec(f32_vec(g_, p + "indexer.k_norm.bias"));
            L.iq_w = c.up_vec(f32_vec(g_, p + "indexer.q_norm.weight")); L.iq_b = c.up_vec(f32_vec(g_, p + "indexer.q_norm.bias"));
            L.iproj = c.up_vec(f32_vec(g_, p + "indexer.proj.weight"));
            L.mwo = c.up_dense({{wo, range_rows(0, N_EMBD), (int64_t) qh0 * MQA_D, (int64_t) L.mq_h * MQA_D}}, L.mq_h * MQA_D, o_.q8);
            alloc_kv(c, L);
        }
        if (L.ffn != FFN_NONE) {
            L.ffn_norm = c.up_vec(f32_vec(g_, p + "ffn_norm.weight"));
            L.hc_ffn_read = c.up_vec(f32_vec(g_, p + "hc_ffn_read.weight"));
            L.hc_ffn_mix = c.up_vec(f32_vec(g_, p + "hc_ffn_mix.weight"));
            L.hc_ffn_write = c.up_vec(f32_vec(g_, p + "hc_ffn_write.weight"));
        }
        if (L.ffn == FFN_DENSE) {
            L.up = c.up_dense({{hm(g_, p + "ffn_up.weight"), range_rows(c.ff0, c.ffn_rows), 0, N_EMBD}}, N_EMBD, o_.q8);
            L.down = c.up_dense({{hm(g_, p + "ffn_down.weight"), range_rows(0, N_EMBD), c.ff0, c.ffn_rows}}, c.ffn_rows, o_.q8); L.up_rows = c.ffn_rows;
        } else if (L.ffn == FFN_MOE) {
            L.hc_moe_read = c.up_vec(f32_vec(g_, p + "hc_moe_read.weight"));
            L.pre_exp_norm = c.up_vec(f32_vec(g_, p + "ffn_pre_exp_norm.weight"));
            static const bool router_f32 = std::getenv("NC_ROUTER_F32") && std::atoi(std::getenv("NC_ROUTER_F32")) != 0;
            {
                const std::vector<float> rv = f32_vec(g_, p + "ffn_gate_inp.weight");
                if (router_f32) {
                    L.router = c.up_vec(rv);
                } else {
                    std::vector<__half> rh(rv.size());
                    for (size_t i = 0; i < rv.size(); ++i) rh[i] = __float2half(rv[i]);
                    L.router_h = c.up_vec(rh);
                }
            }
            L.probs_b = c.up_vec(f32_vec(g_, p + "exp_probs_b.bias"));
            L.routed_norm = c.up_vec(f32_vec(g_, p + "ffn_routed_norm.weight"));
            L.lat_down = c.up_dense({{hm(g_, p + "ffn_latent_down.weight"), range_rows(0, LATENT), 0, N_EMBD}}, N_EMBD, o_.q8);
            L.sh_up = c.up_dense({{hm(g_, p + "ffn_up_shexp.weight"), range_rows(sh0, shn), 0, N_EMBD}}, N_EMBD, o_.q8);
            L.sh_down = c.up_dense({{hm(g_, p + "ffn_down_shexp.weight"), range_rows(0, N_EMBD), sh0, shn}}, shn, o_.q8);
            L.lat_up = c.up_dense({{hm(g_, p + "ffn_latent_up.weight"), range_rows(lu0, lun), 0, LATENT}}, LATENT, o_.q8);
            L.sh_rows = shn; L.lu_r0 = lu0; L.lu_r1 = lu0 + lun;
            if (!c.slots) { c.slots = c.alloc<int>((size_t) N_LAYER * N_EXPERT); if (fetch_on()) c.hsls = c.alloc<int>((size_t) N_LAYER * N_EXPERT); }
            L.slot = c.slots + (size_t) il * N_EXPERT;
            if (fetch_on()) L.hsl = c.hsls + (size_t) il * N_EXPERT;
        }
    }
    {
        c.outw = c.up_dense({{hm(g_, "output.weight"), range_rows(c.out_r0, c.out_rows), 0, N_EMBD}}, N_EMBD, o_.q8);
        c.hc_head = c.up_vec(f32_vec(g_, "hc_head_read.weight"));
        c.out_norm = c.up_vec(f32_vec(g_, "output_norm.weight"));
    }
    // scratch
    const size_t T = MAXT;
    c.pt = c.alloc<int>((size_t) S_ * mp_); c.rmeta = c.alloc<int>(5 * MAXT); c.pgl = c.alloc<int>((size_t) mp_);
    CK(cudaMemset(c.rmeta, 0, sizeof(int) * 5 * MAXT));
    if (S_ > 1) {
        std::vector<GdpSlotPtr> gp;
        for (auto& L : c.L) if (L.mix == MIX_GDP) gp.push_back({L.state_hist, L.conv_hist, L.sstate, L.sconv});
        c.n_gdp = (int) gp.size();
        c.gdpp = c.up_vec(gp);
    }
    c.S = c.alloc<float>(T * 3 * N_EMBD);
    c.cur = c.alloc<float>(T * N_EMBD); c.sc = c.alloc<float>(T * N_EMBD); c.xf = c.alloc<float>(T * N_EMBD);
    c.proj = c.alloc<float>(T * max_proj); c.gout = c.alloc<float>(T * std::max(GDP_INNER, MQA_H * MQA_D));
    c.partA = c.alloc<float>(T * XW_A); c.sumA = c.alloc<float>(T * XW_A);
    c.partB = c.alloc<float>(T * N_EMBD); c.sumB = c.alloc<float>(T * N_EMBD);
    c.rlog = c.alloc<float>(T * N_EXPERT); c.ids = c.alloc<int>(T * N_USED); c.wts = c.alloc<float>(T * N_USED);
    c.latent = c.alloc<float>(T * LATENT); c.hq = c.alloc<int8_t>(T * N_USED * FF_EXP); c.hd = c.alloc<float>(T * N_USED * FF_EXP / 32); c.hp = c.alloc<float>(T * N_USED * LATENT);
    c.ffh = c.alloc<float>(T * std::max(FF_DENSE, FF_SHARED)); c.lnorm = c.alloc<float>(T * LATENT);
    c.ikn = c.alloc<float>(T * IDX_D); c.iqn = c.alloc<float>(T * N_EMBD); c.iq = c.alloc<float>(T * IDX_H * IDX_D);
    c.iw = c.alloc<float>(T * IDX_H);
    if (o_.bank_hot) c.sparse=c.alloc<ValueBlock>(T*IDX_TOPK/KV_PAGE);
    c.isc = c.alloc<float>(T * (size_t) o_.ctx); c.isel = c.alloc<int>(T * IDX_TOPK);
    {
        const size_t xk = std::max({(size_t) N_EMBD, (size_t) FF_DENSE, (size_t) FF_SHARED, (size_t) (2 * N_EMBD)});
        c.xq = c.alloc<int8_t>(T * xk); c.xd = c.alloc<float>(T * (xk / 32));
        c.xq2 = c.alloc<int8_t>(T * N_EMBD); c.xd2 = c.alloc<float>(T * (N_EMBD / 32));
        c.tk_rows = (o_.pf_T > 0) ? 128 : MAXT;
        c.tk_eq_cap = 2048;
        c.tk_hist = c.alloc<uint32_t>((size_t) c.tk_rows * 2048);
        c.tk_state = c.alloc<uint32_t>((size_t) c.tk_rows * 4);
        c.tk_gcnt = c.alloc<uint32_t>((size_t) c.tk_rows);
        c.tk_eqc = c.alloc<uint32_t>((size_t) c.tk_rows);
        c.tk_eq = c.alloc<int>((size_t) c.tk_rows * c.tk_eq_cap);
        CK(cudaMemset(c.tk_hist, 0, sizeof(uint32_t) * (size_t) c.tk_rows * 2048));
    }
    const int nch = IDX_TOPK / ATT_CH;
    c.pm = c.alloc<float>(T * nch * MQA_H); c.pl = c.alloc<float>(T * nch * MQA_H);
    c.po = c.alloc<float>(T * nch * MQA_H * MQA_D); c.att = c.alloc<float>(T * MQA_H * MQA_D);
    c.logits = c.alloc<float>(T * (size_t) c.out_rows);
    c.exp_mx4c = c.alloc<ExpMx4cWork>(1);
    c.gs_bmax = c.alloc<float>(T * GSMP_G); c.gs_bidx = c.alloc<int>(T * GSMP_G);
    c.gs_gmax = c.alloc<float>(T * GSMP_G); c.gs_gidx = c.alloc<int>(T * GSMP_G);
    c.gs_glmax = c.alloc<float>(T); c.gs_gamax = c.alloc<int>(T);
    c.pf.max_proj = max_proj;
    if (o_.pf_T > 0) pf_setup(c);
    if (c.idx == 0 && mg_) {
        if (G_ == 1 && o_.pf_auto && !mtp_fits(c)) {
            std::fprintf(stderr, "NOTE this card has no room for the drafter (--mtp): answers are written without it, which is slower\n");
            mg_.reset();
        } else load_mtp(c);
    }
}

// what a card has left for prompts, chats and experts
size_t Engine::room(Card& c) {
    CK(cudaSetDevice(c.dev));
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    const size_t keep = (size_t) o_.reserve_mib << 20;
    return fr > keep ? fr - keep : 0;
}

// One card: is there room for the drafter beside the smallest work space for prompts?
bool Engine::mtp_fits(Card& c) {
    const int T = c.pf.T;
    c.pf.T = 1024;
    const size_t kv = o_.bank_hot ? 0 : (size_t) o_.ctx * (2 * MQA_D + IDX_D) * (o_.kv_q8 ? 17 : 32) / 16;   // (banks lie in the pool)
    const size_t need = MTP_BYTES + kv + pf_layout(c, c.pf.max_proj, nullptr);
    c.pf.T = T;
    return need <= room(c);
}

// "auto": the prompt chunk, the same on every card, becomes smaller when its work space would take too much of the experts' VRAM
// or, with the chats' K/V banks, leave them too little.  (12 GB cards with up to eight full chats keep the largest chunk.)
void Engine::fit_prompt() {
    if (o_.pf_T <= 0 || !o_.pf_auto) return;
    const auto fits = [&](int T) {
        for (Card& c : cards_) {
            c.pf.T = T;
            const size_t have = room(c), pf = pf_layout(c, c.pf.max_proj, nullptr), banks = o_.bank_hot ? c.bank.bytes(page_count()) : 0;
            if (pf > have * (T > 2048 ? 45 : 70) / 100 || pf + banks > have * (T > 2048 ? 80 : 95) / 100) return false;   // (one card: reading 1024 at once is a third slower than 2048 and writes no faster)
        }
        return true;
    };
    int T = o_.pf_T;
    for (int t : {8192, 6144, 4096, 3072, 2048, 1024}) {
        if (fits(T)) break;
        if (t < T) T = t;
    }
    o_.pf_T = T;
    for (Card& c : cards_) c.pf.T = T;
}

// the expert pool: everything left minus the reserve
void Engine::open_pool(Card& c) {
    CK(cudaSetDevice(c.dev));
    const size_t max_proj = c.pf.max_proj, pf_bytes = o_.pf_T > 0 ? pf_layout(c, max_proj, nullptr) : 0;
    if (fetch_on()) c.fstage = c.alloc<uint8_t>((size_t) FETCH_MAX * (size_t) max_units_ * UNIT);
    c.n_slots = (int) std::min((int64_t) (room(c) / (size_t) UNIT), all_units_ + max_units_) / max_units_ * max_units_;
    if (c.n_slots > 0) c.pool = c.alloc<uint8_t>((size_t) c.n_slots * UNIT);
    if (o_.pf_T > 0) {   // the prompt scratch lives in the pool's last slots (the coldest experts) while a prompt is read
        const size_t step = (size_t) max_units_ * UNIT;
        const int K = (int) ((pf_bytes + step - 1) / step) * max_units_;
        if (K > c.n_slots) throw std::runtime_error("not enough VRAM on card " + std::to_string(c.idx) + " to read " + std::to_string(c.pf.T) + " prompt tokens at once: use a smaller --prompt-chunk");
        c.pf.borrow0 = c.pf.low = c.n_slots - K;
        pf_layout(c, max_proj, c.pool + (size_t) c.pf.borrow0 * UNIT);
        std::fprintf(stderr, "INFO card %d prompt scratch: %d rows, %.0f MiB in %d borrowed expert slots\n", c.idx, c.pf.T, pf_bytes / 1048576.0, K / max_units_);
    }
}

void Engine::assign_experts() {
    // which experts each MoE layer keeps in VRAM: the most-hit ones (profile) or, without one, by id
    std::vector<int> moe;
    for (int il = 0; il < N_LAYER; ++il) if (ffn_of(il) == FFN_MOE) moe.push_back(il);
    std::vector<std::vector<double>> score(N_LAYER, std::vector<double>(N_EXPERT, 0.0));
    if (!o_.profile_in.empty()) {
        std::ifstream f(o_.profile_in);
        int il, e; double n;
        while (f >> il >> e >> n) if (il >= 0 && il < N_LAYER && e >= 0 && e < N_EXPERT) score[(size_t) il][(size_t) e] = n;
    }
    // global ranking over (layer, expert) by profile hit share; without a profile, equal shares per layer
    struct Cand { double s; int il, e; };
    std::vector<Cand> all;
    for (int il : moe) {
        double tot = 0; for (double v : score[(size_t) il]) tot += v;
        for (int e = 0; e < N_EXPERT; ++e)
            all.push_back({tot > 0 ? score[(size_t) il][(size_t) e] / tot : (double) (N_EXPERT - e) / (N_EXPERT * 1e6), il, e});
    }
    std::stable_sort(all.begin(), all.end(), [](const Cand& a, const Cand& b) { return a.s > b.s; });
    if (o_.profile_in.empty()) {
        // no profile: round-robin over layers so every layer gets the same count
        std::stable_sort(all.begin(), all.end(), [](const Cand& a, const Cand& b) { return a.e < b.e; });
    }
    std::vector<int> used((size_t) G_, 0);
    std::vector<std::vector<int>> slot((size_t) G_ * N_LAYER, std::vector<int>(N_EXPERT, -1));
    for (int il : moe) cards_[0].L[(size_t) il].on_gpu.assign(N_EXPERT, 0);
    int rr = 0;
    struct Load { int il, e, slot; };
    std::vector<std::vector<Load>> loads((size_t) G_);
    for (const Cand& c : all) {
        const int u = xs_[c.il].units;
        int pick = -1, at = 0;
        for (int k = 0; k < G_; ++k) {
            const int gi = (rr + k) % G_;
            const Card& cd = cards_[(size_t) gi];
            at = used[(size_t) gi];
            if (o_.pf_T > 0 && at < cd.pf.borrow0 && at + u > cd.pf.borrow0) at = cd.pf.borrow0;   // none lies across the prompt scratch's edge
            if (at + u <= cd.n_slots) { pick = gi; break; }
        }
        if (pick < 0) { if (max_units_ == u) break; continue; }   // full (smaller experts may still fit)
        rr = (pick + 1) % G_;
        slot[(size_t) pick * N_LAYER + c.il][(size_t) c.e] = at;
        used[(size_t) pick] = at + u;
        loads[(size_t) pick].push_back({c.il, c.e, at});
        cards_[0].L[(size_t) c.il].on_gpu[(size_t) c.e] = 1;
    }
    for (int il : moe) for (int gi = 1; gi < G_; ++gi) cards_[(size_t) gi].L[(size_t) il].on_gpu = cards_[0].L[(size_t) il].on_gpu;
    for (int il : moe) for (int gi = 0; gi < G_; ++gi) cards_[(size_t) gi].L[(size_t) il].slot_h = slot[(size_t) gi * N_LAYER + il];
    // upload: slot tables, then the experts, each card on its own thread and in file order (the file may be on a slow disk)
    long total = 0;
    std::vector<std::string> errs((size_t) G_);
    std::vector<std::thread> up;
    for (int gi = 0; gi < G_; ++gi) {
        total += (long) loads[(size_t) gi].size();
        placed_.push_back((int) loads[(size_t) gi].size());
        up.emplace_back([&, gi] {
            try {
                Card& c = cards_[(size_t) gi];
                auto& ld = loads[(size_t) gi];
                std::sort(ld.begin(), ld.end(), [](const Load& a, const Load& b) { return a.il != b.il ? a.il < b.il : a.e < b.e; });
                std::vector<uint8_t> stage((size_t) max_units_ * UNIT);
                CK(cudaSetDevice(c.dev));
                for (int il : moe) CK(cudaMemcpy(c.L[(size_t) il].slot, slot[(size_t) gi * N_LAYER + il].data(), sizeof(int) * N_EXPERT, cudaMemcpyHostToDevice));
                for (const Load& l : ld) {
                    xs_[l.il].repack(l.e, stage.data());
                    CK(cudaMemcpy(c.pool + (size_t) l.slot * UNIT, stage.data(), (size_t) xs_[l.il].lay.bytes(), cudaMemcpyHostToDevice));
                }
            } catch (const std::exception& e) { errs[(size_t) gi] = e.what(); }
        });
    }
    for (auto& t : up) t.join();
    for (const std::string& e : errs) if (!e.empty()) throw std::runtime_error(e);
    // the rest: the pinned host pool the CPU (and, for prompts, the cards over PCIe) read
    std::vector<Load> host;
    hpool_n_ = 0;
    for (int il : moe) {
        Layer& L0 = cards_[0].L[(size_t) il];
        L0.hslot.assign(N_EXPERT, -1);
        for (int e = 0; e < N_EXPERT; ++e) if (!L0.on_gpu[(size_t) e]) { L0.hslot[(size_t) e] = (int) hpool_n_; host.push_back({il, e, (int) hpool_n_}); hpool_n_ += (size_t) xs_[il].units; }
    }
    size_t nborrow = 0;   // after the adaptive cache's spares: the pinned copies of every card's borrowed prompt slots
    if (o_.pf_T > 0) for (auto& c : cards_) nborrow += (size_t) (c.n_slots - c.pf.borrow0);
    if (hpool_n_ || nborrow) {
        const double th = now_s();
        // spare host slots for the adaptive cache's victims in flight
        ad_extra_ = std::getenv("NC_ADAPT_EVERY") && std::atoi(std::getenv("NC_ADAPT_EVERY")) > 0
                        ? (std::getenv("NC_ADAPT_EXTRA") ? std::max(1, std::atoi(std::getenv("NC_ADAPT_EXTRA"))) : 96) : 0;
        if (ad_extra_) ad_extra_ = adapt_spares((int) hpool_n_, ad_extra_);   // now in units
        if (o_.bank_hot) for (auto& c: cards_) {
            c.mirror_base=(int)(hpool_n_+ad_extra_+nborrow);
            nborrow+=c.mirror_slots;
        }
        CK(cudaHostAlloc((void**) &hpool_, (hpool_n_ + (size_t) ad_extra_ + nborrow) * (size_t) UNIT, cudaHostAllocPortable | cudaHostAllocMapped));
        if (o_.bank_hot) for (auto& c: cards_) c.mirror=hpool_+(size_t)c.mirror_base*UNIT;
        size_t b = hpool_n_ + (size_t) ad_extra_;
        if (o_.pf_T > 0) for (auto& c : cards_) { c.pf.bbase = (int) b; b += (size_t) (c.n_slots - c.pf.borrow0); }
#pragma omp parallel for schedule(dynamic, 4)
        for (long long i = 0; i < (long long) host.size(); ++i) xs_[host[(size_t) i].il].repack(host[(size_t) i].e, hpool_ + (size_t) host[(size_t) i].slot * UNIT);
        std::fprintf(stderr, "INFO host expert pool: %zu experts, %.1f GiB pinned in %.1f s; CPU experts use %s kernels\n", host.size(),
                     hpool_n_ * (double) UNIT / (1 << 30), now_s() - th, cpu_path());
    }
    std::fprintf(stderr, "INFO experts in VRAM: %ld of %d (%.1f%%)%s\n", total, 28 * N_EXPERT, 100.0 * total / (28 * N_EXPERT),
                 o_.profile_in.empty() ? "" : " by profile");
    hits_.assign(N_LAYER, std::vector<uint32_t>(N_EXPERT, 0));
    fetch_ = fetch_on() && hpool_n_ > 0;
    if (fetch_) for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        CK(cudaStreamCreateWithFlags(&c.fst, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&c.froute, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&c.fdone, cudaEventDisableTiming));
        c.fslot = c.alloc<int>(N_EXPERT);
    }
}

void Engine::reset_state() {
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        for (auto& L : c.L) {
            if (L.mix == MIX_GDP) {
                const int CHL = c.HL * (GDP_D + GDP_R * (GDP_D + GDP_V));
                CK(cudaMemsetAsync(L.conv_hist, 0, sizeof(float) * 3 * CHL, c.st));
                CK(cudaMemsetAsync(L.state_hist, 0, sizeof(float) * c.HL * GDP_D * GDP_V, c.st));
            }
        }
        CK(cudaStreamSynchronize(c.st));
    }
    gdp_row_ = 0; hb_last_ = -1;
}

// ------------------------------------------------------------------------------------------------------------ CPU side
void Engine::start_cpu() {
    cpu_.reset(new CpuExperts(o_.cpu_threads, o_.cpu_list));
    cpu_q_.resize(64);
    cpu_out_.resize((size_t) MAXT * LATENT);
    cpu_th_ = std::thread([this] { cpu_loop(); });
}
void Engine::stop_cpu() {
    if (!cpu_th_.joinable()) return;
    cpu_quit_.store(true);
    cpu_th_.join();
    cpu_.reset();
}

void Engine::self_check_mx4c() {
    int il = -1;
    for (int l = 0; l < N_LAYER; ++l)
        if (ffn_of(l) == FFN_MOE && xs_[l].lay.mx4c_down && xs_[l].lay.up == EF_MXFP4 && xs_[l].lay.down == EF_MXFP4) { il = l; break; }
    if (il < 0) return;
    const ExpSrc& xs = xs_[il];
    const size_t eb = (size_t) xs.lay.bytes(), dn = (size_t) xs.lay.dn_off();
    std::vector<uint8_t> rm(eb), mx(eb);
    repack_half(EF_MXFP4, xs.up, rm.data());
    repack_half(EF_MXFP4, xs.down, rm.data() + dn);
    std::memcpy(mx.data(), rm.data(), dn);
    repack_down_mx4c256_gguf(xs.down, mx.data() + dn);
    // Test T=2 tokens hitting expert 0 (with realistic distribution producing ~17% relu2c nonzeros)
    constexpr int T = 2;
    std::vector<float> lat(T * LATENT), wts(T * N_USED, 0.f);
    std::vector<int> ids(T * N_USED, 1), hslot(N_EXPERT, -1);
    for (int i = 0; i < T * LATENT; ++i) lat[(size_t) i] = ((float) ((i * 73 + 19) % 251) - 125.f) * 0.015f;
    ids[0] = 0; wts[0] = 0.75f;
    ids[N_USED] = 0; wts[N_USED] = 0.60f;
    hslot[0] = 0;
    // 1. CPU self-check: row-major vs MX4C-256 (both T=2 and T=1 so nt=1 strip128 + dot_up4 are verified!)
    std::vector<float> out_cpu_rm(T * LATENT), out_cpu_mx(T * LATENT), out_cpu_rm1(LATENT), out_cpu_mx1(LATENT);
    CpuJob jrm; jrm.pool = rm.data(); jrm.hslot = hslot.data(); jrm.ids = ids.data(); jrm.wts = wts.data(); jrm.latent = lat.data(); jrm.out = out_cpu_rm.data(); jrm.T = T; jrm.lay = xs.lay; jrm.lay.mx4c_down = false;
    cpu_->run(jrm);
    CpuJob jmx = jrm; jmx.pool = mx.data(); jmx.out = out_cpu_mx.data(); jmx.lay.mx4c_down = true;
    cpu_->run(jmx);
    CpuJob jrm1 = jrm; jrm1.T = 1; jrm1.out = out_cpu_rm1.data();
    cpu_->run(jrm1);
    CpuJob jmx1 = jmx; jmx1.T = 1; jmx1.out = out_cpu_mx1.data();
    cpu_->run(jmx1);
    auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
        double e = 0, n = 0;
        for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; e += d * d; n += (double) a[i] * a[i]; }
        return std::sqrt(e / std::max(1e-12, n));
    };
    const double cpu_err = std::max(rel_l2(out_cpu_rm, out_cpu_mx), rel_l2(out_cpu_rm1, out_cpu_mx1));
    // 2. GPU decode + prefill s8 self-check on card 0
    Card& c = cards_[0];
    CK(cudaSetDevice(c.dev));
    uint8_t *d_rm = nullptr, *d_mx = nullptr;
    int *d_slot = nullptr, *d_ids = nullptr;
    float *d_wts = nullptr, *d_lat = nullptr, *d_out_rm = nullptr, *d_out_mx = nullptr;
    CK(cudaMalloc(&d_rm, eb)); CK(cudaMalloc(&d_mx, eb));
    CK(cudaMalloc(&d_slot, sizeof(int) * N_EXPERT)); CK(cudaMalloc(&d_ids, sizeof(int) * T * N_USED));
    CK(cudaMalloc(&d_wts, sizeof(float) * T * N_USED)); CK(cudaMalloc(&d_lat, sizeof(float) * T * LATENT));
    CK(cudaMalloc(&d_out_rm, sizeof(float) * T * LATENT)); CK(cudaMalloc(&d_out_mx, sizeof(float) * T * LATENT));
    CK(cudaMemcpy(d_rm, rm.data(), eb, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mx, mx.data(), eb, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot, hslot.data(), sizeof(int) * N_EXPERT, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, ids.data(), sizeof(int) * T * N_USED, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wts, wts.data(), sizeof(float) * T * N_USED, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_lat, lat.data(), sizeof(float) * T * LATENT, cudaMemcpyHostToDevice));
    k_exp_up<EF_MXFP4, true, true><<<FF_EXP / 32, 256, 0, c.st>>>(d_rm, d_slot, d_ids, T, d_lat, c.hq, c.hd);
    k_exp_down<EF_MXFP4, true, true><<<LATENT / 8, 128, 0, c.st>>>(d_rm, dn, d_slot, d_ids, d_wts, T, c.hq, c.hd, d_out_rm, LATENT, 0);
    k_exp_up_mx4c<true><<<FF_EXP / 32, 256, 0, c.st>>>(d_mx, d_slot, d_ids, d_wts, T, d_lat, c.exp_mx4c, d_out_mx, LATENT, 0);
    k_exp_down_mx4c<<<dim3(3, 28), 256, 0, c.st>>>(d_mx, dn, c.exp_mx4c, d_out_mx, LATENT);
    std::vector<float> g_rm(T * LATENT), g_mx(T * LATENT);
    CK(cudaMemcpyAsync(g_rm.data(), d_out_rm, sizeof(float) * T * LATENT, cudaMemcpyDeviceToHost, c.st));
    CK(cudaMemcpyAsync(g_mx.data(), d_out_mx, sizeof(float) * T * LATENT, cudaMemcpyDeviceToHost, c.st));
    CK(cudaStreamSynchronize(c.st));
    const double gdec_err = rel_l2(g_rm, g_mx);
    const double gcpu_err = rel_l2(out_cpu_mx, g_mx);
    // 3. GPU prefill k_moe_gemm_s8<1> MX4C vs row-major (should be bit-identical ~0)
    constexpr int M = 16;
    std::vector<int8_t> hhq(M * FF_EXP);
    std::vector<float> hhd(M * (FF_EXP / 32)), hpw(M, 0.5f), p_rm(M * LATENT), p_mx(M * LATENT);
    std::vector<int> hpl(M);
    for (int i = 0; i < M * FF_EXP; ++i) hhq[(size_t) i] = (int8_t) (((i * 37 + 11) % 127) - 63);
    for (int i = 0; i < M * (FF_EXP / 32); ++i) hhd[(size_t) i] = 0.01f * (float) (1 + (i % 7));
    for (int i = 0; i < M; ++i) hpl[(size_t) i] = i * N_USED;
    MoeTile trm{d_rm, 0, M, 0, 0}, tmx{d_mx, 0, M, 0, 0};
    MoeTile *d_trm = nullptr, *d_tmx = nullptr;
    int *d_pl = nullptr; int8_t *d_hq = nullptr; float *d_hd = nullptr, *d_pw = nullptr, *d_prm = nullptr, *d_pmx = nullptr;
    CK(cudaMalloc(&d_trm, sizeof(MoeTile))); CK(cudaMalloc(&d_tmx, sizeof(MoeTile)));
    CK(cudaMalloc(&d_pl, sizeof(int) * M)); CK(cudaMalloc(&d_hq, hhq.size()));
    CK(cudaMalloc(&d_hd, sizeof(float) * hhd.size())); CK(cudaMalloc(&d_pw, sizeof(float) * M * N_USED));
    CK(cudaMalloc(&d_prm, sizeof(float) * M * LATENT)); CK(cudaMalloc(&d_pmx, sizeof(float) * M * LATENT));
    std::vector<float> hpw_full(M * N_USED, 0.5f);
    CK(cudaMemcpy(d_trm, &trm, sizeof(MoeTile), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tmx, &tmx, sizeof(MoeTile), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pl, hpl.data(), sizeof(int) * M, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hq, hhq.data(), hhq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hd, hhd.data(), sizeof(float) * hhd.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pw, hpw_full.data(), sizeof(float) * M * N_USED, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_prm, 0, sizeof(float) * M * LATENT));
    CK(cudaMemset(d_pmx, 0, sizeof(float) * M * LATENT));
    k_moe_gemm_s8<1, false, false><<<dim3(LATENT / 128, 1), 256, 0, c.st>>>(d_trm, d_pl, d_hq, d_hd, d_pw, nullptr, nullptr, d_prm, LATENT, dn);
    k_moe_gemm_s8<1, true, true><<<dim3(LATENT / 128, 1), 256, 0, c.st>>>(d_tmx, d_pl, d_hq, d_hd, d_pw, nullptr, nullptr, d_pmx, LATENT, dn);
    CK(cudaMemcpyAsync(p_rm.data(), d_prm, sizeof(float) * M * LATENT, cudaMemcpyDeviceToHost, c.st));
    CK(cudaMemcpyAsync(p_mx.data(), d_pmx, sizeof(float) * M * LATENT, cudaMemcpyDeviceToHost, c.st));
    CK(cudaStreamSynchronize(c.st));
    const double pf_err = rel_l2(p_rm, p_mx);
    cudaFree(d_rm); cudaFree(d_mx); cudaFree(d_slot); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_lat);
    cudaFree(d_out_rm); cudaFree(d_out_mx); cudaFree(d_trm); cudaFree(d_tmx); cudaFree(d_pl);
    cudaFree(d_hq); cudaFree(d_hd); cudaFree(d_pw); cudaFree(d_prm); cudaFree(d_pmx);
    std::fprintf(stderr, "INFO MX4C-256 self-check (L%d E0): cpu_vs_rm=%.2e gpu_vs_rm=%.2e cpu_vs_gpu=%.2e pf_s8=%.2e\n",
                 il, cpu_err, gdec_err, gcpu_err, pf_err);
    // The cards and AVX-512 multiply this layout with float activations and must agree with each other; the AVX2 kernel rounds the activations
    // to 8 bits as the row-major layout does, so it must agree with that one (and with the cards to the cost of the rounding).
    const double same = cpu_->mx4c_int8() ? cpu_err : gcpu_err;
    if (same > 1e-4 || cpu_err > 1e-2 || gdec_err > 1e-2 || gcpu_err > 1e-2 || pf_err > 1e-5)
        throw std::runtime_error("MX4C-256 self-check failed");
}
void Engine::cpu_loop() {
    // the driver: per forward (a new generation), for each queued MoE layer in order, wait for card 0's routing, run the
    // CPU experts, and post the result into exchange A
    cpu_->pin_caller();
    uint32_t seen = 0;
    for (;;) {
        uint32_t gen, spins = 0;
        bool idle = false;
        double idle0 = now_s();
        while ((gen = cpu_gen_.load(std::memory_order_acquire)) == seen) {
            if (cpu_quit_.load()) return;
            if (pc_ack_.load(std::memory_order_relaxed) != pc_req_.load(std::memory_order_acquire)) { pf_cpu_run(); pc_ack_.fetch_add(1, std::memory_order_release); idle0 = now_s(); idle = false; continue; }
            if (xq_tail_.load() != xq_head_.load(std::memory_order_acquire)) { const uint32_t tl = xq_tail_.load(); xrun(xq_[tl % XQN]); xq_tail_.store(tl + 1, std::memory_order_release); idle0 = now_s(); idle = false; continue; }
            if (idle) std::this_thread::sleep_for(std::chrono::microseconds(250));   // looks 4,000 times a second
            else if (++spins % 1024 == 0) idle = now_s() - idle0 > IDLE_SPIN_MS * 1e-3;
            else _mm_pause();
        }
        seen = gen;
        const int n = cpu_q_n_.load(std::memory_order_acquire);
        for (int next = 0; next < n; ++next) {
            const CpuWork w = cpu_q_[(size_t) next];
            while (*(volatile uint32_t*) r_flag_ != w.epoch) { if (cpu_quit_.load()) return; _mm_pause(); }
            std::atomic_thread_fence(std::memory_order_acquire);
            const double t0 = now_s();
            Layer& L = cards_[0].L[(size_t) w.layer];
            for (int i = 0; i < w.T * N_USED; ++i) hits_[(size_t) w.layer][(size_t) r_ids_[i]]++;
            if (ad_every_ > 0) for (int i = 0; i < w.T * N_USED; ++i) ad_cnt_[(size_t) w.layer * N_EXPERT + (size_t) r_ids_[i]]++;
            static const bool skip = std::getenv("NC_SKIP_CPU") != nullptr;   // timing experiments only: wrong output
            CpuJob j;
            if (skip) { std::memset(cpu_out_.data(), 0, sizeof(float) * (size_t) w.T * LATENT); goto post; }
            j.pool = hpool_; j.hslot = L.hslot.data(); j.ids = r_ids_; j.wts = r_wts_; j.latent = r_lat_;
            j.out = cpu_out_.data(); j.T = w.T; j.lay = xs_[w.layer].lay;
            {
                const int np = w.T * N_USED; int on[MAXT * N_USED], u[MAXT * N_USED], cnt[MAXT * N_USED], pick[FETCH_MAX * MAX_CARDS], k = 0, hs[N_EXPERT];
                if (w.f.fetch > 0) {
                    for (int i = 0; i < np; ++i) on[i] = L.hslot[(size_t) r_ids_[i]];
                    k = fetch_pick(r_ids_, on, np, w.f, pick, u, cnt);
                    if (k) { std::memcpy(hs, L.hslot.data(), sizeof hs); for (int i = 0; i < k; ++i) hs[pick[i]] = -1; j.hslot = hs; }
                }
                const double tj = now_s(); const long n0 = cpu_->n_experts;
                cpu_->run(j);
                const long ne = cpu_->n_experts - n0;
                n_fetch_ += k; n_miss_ += k + ne;
                if (ne > 0) { const int o = cpu_ns_[w.layer].load(), x = (int) ((now_s() - tj) * 1e9 / (double) ne); cpu_ns_[w.layer].store(o ? o + (x - o) / 16 : x); }
            }
            post:
            const int slot = (int) (w.epoch % NSLOT);
            float* dst = xbuf_ + ((size_t) slot * (MAX_CARDS + 1) + MAX_CARDS) * xcap_;
            std::memcpy(dst, cpu_out_.data(), sizeof(float) * (size_t) w.T * LATENT);
            std::atomic_thread_fence(std::memory_order_release);
            *(volatile uint32_t*) (xflag_ + slot * (MAX_CARDS + 1) + MAX_CARDS) = w.epoch;
            t_cpu += now_s() - t0;
            ++n_cpu_jobs;
            cpu_q_done_.fetch_add(1, std::memory_order_acq_rel);
        }
    }
}

// what fetch_pick weighs for a layer: the measured CPU time of an expert (0 until there is one: nothing is fetched then) and PCIe's
FetchCost Engine::fetch_cost(int il) const {
    FetchCost f; f.cpu = cpu_ns_[il].load();
    if (!f.cpu) return f;
    double bw = 1e30; for (int g = 0; g < G_; ++g) bw = std::min(bw, pc_bw_[g] > 0 ? pc_bw_[g] : 6e9);
    f.fetch = std::max(1, (int) ((double) xs_[il].lay.bytes() / bw * 1e9)); f.first = FETCH_FIRST; f.busy = FETCH_BUSY; f.cards = G_;
    return f;
}

// ------------------------------------------------------------------------------------------------------------- forward
void Engine::forward(const int* tok, int T, int pos0) { forward_impl(tok, T, pos0, false, pos0 + T); }

void Engine::forward_rows(const int* tok, int T, const int* rpos, const int* rslot, const int* seg,
                          const RowSmp* rsmp, int* gtoks, int* gbad) {
    if (T < 1 || T > MAXT) throw std::runtime_error("forward T");
    int maxn = 0;
    for (int t = 0; t < T; ++t) {
        h_meta_[t] = rpos[t]; h_meta_[MAXT + t] = rslot[t]; h_meta_[2 * MAXT + t] = seg[t];
        maxn = std::max(maxn, rpos[t] + 1);
    }
    forward_impl(tok, T, 0, true, maxn, rsmp, gtoks, gbad);
}

void Engine::sync_pt() {   // keeps the caller's current device
    if (!pt_dirty_) return;
    int cur = 0; CK(cudaGetDevice(&cur));
    for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaMemcpyAsync(c.pt, pt_.data(), sizeof(int) * pt_.size(), cudaMemcpyHostToDevice, c.st)); }
    CK(cudaSetDevice(cur));
    pt_dirty_ = false;
}

void Engine::set_pages(int s, const std::vector<int>& pages) {
    if (s < 0 || s >= S_ || (int) pages.size() > mp_) throw std::runtime_error("set_pages");
    for (size_t i = 0; i < pages.size(); ++i) pt_[(size_t) s * mp_ + i] = pages[i];
    pt_dirty_ = true;
}

void Engine::slot_reset(int s) {
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        for (auto& L : c.L) if (L.mix == MIX_GDP && L.sstate) {
            const size_t CHL = (size_t) c.HL * (GDP_D + GDP_R * (GDP_D + GDP_V)), SH = (size_t) c.HL * GDP_D * GDP_V;
            CK(cudaMemsetAsync(L.sconv + (size_t) s * 3 * CHL, 0, sizeof(float) * 3 * CHL, c.st));
            CK(cudaMemsetAsync(L.sstate + (size_t) s * SH, 0, sizeof(float) * SH, c.st));
        }
    }
}

void Engine::commit(const int* rows, const int* slots, int n) {
    if (n < 1 || n > MAXT) throw std::runtime_error("commit");
    CommitRows cr{};
    for (int i = 0; i < n; ++i) { cr.row[i] = rows[i]; cr.slot[i] = slots[i]; }
    for (auto& c : cards_) {   // stream-ordered after the forward that wrote the rows, before the next that reads the slots
        if (!c.n_gdp) continue;
        CK(cudaSetDevice(c.dev));
        const int CHL = c.HL * (GDP_D + GDP_R * (GDP_D + GDP_V));
        k_gdp_commit<<<dim3((unsigned) c.n_gdp, (unsigned) n), 256, 0, c.st>>>(c.gdpp, c.HL * GDP_D * GDP_V, 3 * CHL, cr);
    }
}

// K/V arrays of a card in blob order (MTP's last, card 0 only): (pointer, bytes per row)
static void kv_arrays(Card& c, Layer* mtp, std::vector<std::pair<uint8_t*, size_t>>& out) {
    out.clear();
    auto add = [&](Layer& L) {
        if (L.kq) {
            out.push_back({(uint8_t*) L.kq, MQA_D}); out.push_back({(uint8_t*) L.vq, MQA_D}); out.push_back({(uint8_t*) L.iq8, IDX_D});
            out.push_back({(uint8_t*) L.kd, MQA_D / 16}); out.push_back({(uint8_t*) L.vd, MQA_D / 16}); out.push_back({(uint8_t*) L.idd, IDX_D / 16});
        } else if (L.kc) {
            out.push_back({(uint8_t*) L.kc, 2 * MQA_D}); out.push_back({(uint8_t*) L.vc, 2 * MQA_D}); out.push_back({(uint8_t*) L.ic, 2 * IDX_D});
        }
    };
    for (auto& L : c.L) if (L.mix == MIX_MQA) add(L);
    if (mtp) add(*mtp);
}

// --mqa-split 1 (default): every card holds the same K/V, the blob is card 0's and every card loads it; else each card's
// own layers' K/V, one blob segment per card.  Card 0's segment ends with MTP's layer.
size_t Engine::kv_page_bytes() const {
    if (o_.bank_hot) return cards_[0].bank.layers*sizeof(Q8Page);
    size_t b = 0;
    for (auto& c : cards_) {
        if (o_.mqa_split && c.idx > 0) break;
        std::vector<std::pair<uint8_t*, size_t>> a;
        kv_arrays(const_cast<Card&>(c), c.idx == 0 && mtp_.on ? const_cast<Layer*>(&mtp_.L) : nullptr, a);
        for (auto& x : a) b += x.second * KV_PAGE;
    }
    return b;
}

size_t Engine::state_bytes() const {
    size_t b = 0;
    for (auto& c : cards_) {
        const size_t CHL = (size_t) c.HL * (GDP_D + GDP_R * (GDP_D + GDP_V)), SH = (size_t) c.HL * GDP_D * GDP_V;
        for (auto& L : c.L) if (L.mix == MIX_GDP && L.sstate) b += sizeof(float) * (SH + 3 * CHL);
    }
    if (mtp_.on && mtp_.hbs) b += sizeof(float) * (size_t) MAXT * N_EMBD;
    return b;
}

void Engine::state_save(int s, uint8_t* dst) {
    size_t off = 0;
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        const size_t CHL = (size_t) c.HL * (GDP_D + GDP_R * (GDP_D + GDP_V)), SH = (size_t) c.HL * GDP_D * GDP_V;
        for (auto& L : c.L) if (L.mix == MIX_GDP && L.sstate) {
            CK(cudaMemcpyAsync(dst + off, L.sstate + (size_t) s * SH, sizeof(float) * SH, cudaMemcpyDeviceToHost, c.st)); off += sizeof(float) * SH;
            CK(cudaMemcpyAsync(dst + off, L.sconv + (size_t) s * 3 * CHL, sizeof(float) * 3 * CHL, cudaMemcpyDeviceToHost, c.st)); off += sizeof(float) * 3 * CHL;
        }
    }
    if (mtp_.on && mtp_.hbs) {
        Card& c = cards_[0]; CK(cudaSetDevice(c.dev));
        CK(cudaMemcpyAsync(dst + off, mtp_.hbs + (size_t) s * MAXT * N_EMBD, sizeof(float) * MAXT * N_EMBD, cudaMemcpyDeviceToHost, c.st));
    }
    for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
}

void Engine::state_load(int s, const uint8_t* src) {
    size_t off = 0;
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        const size_t CHL = (size_t) c.HL * (GDP_D + GDP_R * (GDP_D + GDP_V)), SH = (size_t) c.HL * GDP_D * GDP_V;
        for (auto& L : c.L) if (L.mix == MIX_GDP && L.sstate) {
            CK(cudaMemcpyAsync(L.sstate + (size_t) s * SH, src + off, sizeof(float) * SH, cudaMemcpyHostToDevice, c.st)); off += sizeof(float) * SH;
            CK(cudaMemcpyAsync(L.sconv + (size_t) s * 3 * CHL, src + off, sizeof(float) * 3 * CHL, cudaMemcpyHostToDevice, c.st)); off += sizeof(float) * 3 * CHL;
        }
    }
    if (mtp_.on && mtp_.hbs) {
        Card& c = cards_[0]; CK(cudaSetDevice(c.dev));
        CK(cudaMemcpyAsync(mtp_.hbs + (size_t) s * MAXT * N_EMBD, src + off, sizeof(float) * MAXT * N_EMBD, cudaMemcpyHostToDevice, c.st));
    }
    for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
}

void Engine::kv_save(const int* pages, int n, uint8_t* dst, int nb) {
    if (n <= 0) return;
    if (nb < n) nb = n;
    if (o_.bank_hot) return bank_transfer(pages,n,dst,nb,true);
    size_t off = 0;
    for (auto& c : cards_) {
        if (o_.mqa_split && c.idx > 0) break;
        CK(cudaSetDevice(c.dev));
        std::vector<std::pair<uint8_t*, size_t>> a;
        kv_arrays(c, c.idx == 0 && mtp_.on ? &mtp_.L : nullptr, a);
        CK(cudaMemcpyAsync(c.pgl, pages, sizeof(int) * (size_t) n, cudaMemcpyHostToDevice, c.st));
        for (auto& x : a) { k_kv_pages<<<(unsigned) n, 256, 0, c.st>>>(x.first, dst + off, x.second, c.pgl, 1); off += (size_t) nb * KV_PAGE * x.second; }
    }
    for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
}

void Engine::kv_load(const int* pages, int n, const uint8_t* src, int nb) {
    if (n <= 0) return;
    if (nb < n) nb = n;
    if (o_.bank_hot) return bank_transfer(pages,n,const_cast<uint8_t*>(src),nb,false);
    size_t off = 0;
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        std::vector<std::pair<uint8_t*, size_t>> a;
        kv_arrays(c, c.idx == 0 && mtp_.on ? &mtp_.L : nullptr, a);
        CK(cudaMemcpyAsync(c.pgl, pages, sizeof(int) * (size_t) n, cudaMemcpyHostToDevice, c.st));
        if (o_.mqa_split) off = 0;   // every card reads card 0's arrays (its own list is that list without MTP's)
        for (auto& x : a) { k_kv_pages<<<(unsigned) n, 256, 0, c.st>>>(x.first, const_cast<uint8_t*>(src) + off, x.second, c.pgl, 0); off += (size_t) nb * KV_PAGE * x.second; }
    }
    for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
}

void Engine::hb_save(int s, int row0, int n) {
    if (!mtp_.on || !mtp_.hbs) return;
    Card& c = cards_[0];
    CK(cudaSetDevice(c.dev));
    CK(cudaMemcpyAsync(mtp_.hbs + (size_t) s * MAXT * N_EMBD, mtp_.hb + (size_t) row0 * N_EMBD, sizeof(float) * (size_t) n * N_EMBD,
                       cudaMemcpyDeviceToDevice, c.st));
}

void Engine::forward_impl(const int* tok, int T, int pos0, bool rows, int maxn,
                          const RowSmp* rsmp, int* gtoks, int* gbad) {
    if (T < 1 || T > MAXT) throw std::runtime_error("forward T");
    if (pf_dirty_) pf_end();
    if (pf_restoring_) pf_restore_poll(false);
    if (ad_every_ > 0) adapt();
    if (maxn > o_.ctx) throw std::runtime_error("context full");
    sync_pt();
    const double t_fwd0 = now_s();
    if (prof_) { CK(cudaSetDevice(cards_[(size_t) prof_card_].dev)); n_ev_ = 0; mark(cards_[(size_t) prof_card_], "start"); }
    // embeddings on the host (BF16 rows)
    const int* xtok = vis_ids(tok, T);
    for (int t = 0; t < T; ++t) {
        if (xtok[t] < 0) {   // a picture row
            std::memcpy(h_emb_ + (size_t) t * N_EMBD, vis_arena_ + (size_t) (-1 - xtok[t]) * N_EMBD, sizeof(float) * N_EMBD);
            continue;
        }
        if (xtok[t] >= N_VOCAB) throw std::runtime_error("token id " + std::to_string(xtok[t]) + " at row " + std::to_string(t) + " is outside the vocabulary");
        const uint16_t* r = h_tok_ + (size_t) xtok[t] * N_EMBD;
        for (int i = 0; i < N_EMBD; ++i) { uint32_t b = (uint32_t) r[i] << 16; std::memcpy(h_emb_ + (size_t) t * N_EMBD + i, &b, 4); }
    }
    // the CPU driver's work list for this forward: one entry per MoE layer, keyed by its exchange-A epoch
    std::vector<uint32_t> epA(N_LAYER), epB(N_LAYER);
    std::vector<FetchCost> fcost((size_t) N_LAYER);
    if (fetch_) {
        for (auto& c : cards_) send_table(c, c.hsls, hs_dirty_, [&](size_t il) -> const std::vector<int>& { return cards_[0].L[il].hslot; });
        std::fill(hs_dirty_.begin(), hs_dirty_.end(), 0);
    }
    {
        uint32_t e = epoch_;
        int n = 0;
        for (int il = 0; il < N_LAYER; ++il) {
            epA[(size_t) il] = ++e;
            if (ffn_of(il) != FFN_NONE) epB[(size_t) il] = ++e;
            if (ffn_of(il) == FFN_MOE) { if (fetch_) fcost[(size_t) il] = fetch_cost(il); cpu_q_[(size_t) n++] = {il, epA[(size_t) il], T, fcost[(size_t) il]}; }
        }
        epoch_ = e;
        cpu_q_done_.store(0);
        cpu_q_n_.store(n, std::memory_order_release);
        cpu_gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        CK(cudaMemcpyAsync(c.cur, h_emb_, sizeof(float) * T * N_EMBD, cudaMemcpyHostToDevice, c.st));
        if (rows) CK(cudaMemcpyAsync(c.rmeta, h_meta_, sizeof(int) * 3 * MAXT, cudaMemcpyHostToDevice, c.st));
        k_streams_init<<<(T * N_EMBD + 255) / 256, 256, 0, c.st>>>(c.S, c.cur, N_EMBD, T);
        mark(c, "k_streams_init");
    }
    if (pf_restoring_) pf_restore_pump();
    bool same_sl = true;
    if (rows) for (int t = 1; t < T; ++t) if (h_meta_[MAXT + t] != h_meta_[MAXT]) { same_sl = false; break; }
    static const bool old_hc = std::getenv("NC_OLD_HC") != nullptr && std::atoi(std::getenv("NC_OLD_HC")) != 0;
    static const bool old_gemv_d = std::getenv("NC_OLD_GEMV") != nullptr && std::atoi(std::getenv("NC_OLD_GEMV")) != 0;
    static const bool fuse_qx = !std::getenv("NC_FUSE_QX") || std::atoi(std::getenv("NC_FUSE_QX")) != 0;
    static const bool fuse_xchg = !std::getenv("NC_FUSE_XCHG") || std::atoi(std::getenv("NC_FUSE_XCHG")) != 0;
    static const int fuse_xchg_maxt = std::getenv("NC_FUSE_XCHG_MAXT") ? std::atoi(std::getenv("NC_FUSE_XCHG_MAXT")) : 8;
    static const bool exp_ldcs = !std::getenv("NC_EXP_LDCS") || std::atoi(std::getenv("NC_EXP_LDCS")) != 0;
    static const bool exp_dedup = !std::getenv("NC_EXP_DEDUP") || std::atoi(std::getenv("NC_EXP_DEDUP")) != 0;
    const bool fq = fuse_qx && !old_gemv_d && T <= 8;
    const bool fx = fuse_xchg && T <= fuse_xchg_maxt;
    const bool fuse_hc = !old_hc && o_.dump_layers.empty(), late = late_sum() && fuse_hc;
    const int nA = N_EMBD + LATENT;
    bool pend_w = false;
    int pend_ldu = N_EMBD;
    std::vector<const float*> pend_mix(cards_.size(), nullptr), pend_ww(cards_.size(), nullptr), pend_u(cards_.size(), nullptr);
    for (int il = 0; il < N_LAYER; ++il) {
        const Mixer mx = mixer_of(il);
        const Ffn ff = ffn_of(il);
        for (auto& c : cards_) {
            CK(cudaSetDevice(c.dev));
            Layer& L = c.L[(size_t) il];
            cudaStream_t s = c.st;
            int8_t* xqa = fq ? c.xq : nullptr; float* xda = fq ? c.xd : nullptr;
            int8_t* xqm = fq ? c.xq2 : nullptr; float* xdm = fq ? c.xd2 : nullptr;
            if (ff == FFN_MOE) {
                if (pend_w) {
                    k_hc_write_read2<<<T, 256, 0, s>>>(c.S, pend_mix[c.idx], pend_ww[c.idx], pend_u[c.idx], pend_ldu,
                                                       L.hc_attn_read, L.attn_norm, c.cur, L.hc_moe_read, L.pre_exp_norm, c.sc, N_EMBD, RMS_EPS,
                                                       xqa, xda, xqm, xdm);
                    mark(c, "k_hc_wr2");
                } else if (fuse_hc) {
                    k_hc_read2<<<T, 256, 0, s>>>(c.S, L.hc_attn_read, L.attn_norm, c.cur, L.hc_moe_read, L.pre_exp_norm, c.sc, N_EMBD, RMS_EPS,
                                                 xqa, xda, xqm, xdm);
                    mark(c, "k_hc_read2");
                } else {
                    k_hc_read<<<T, 256, 0, s>>>(c.S, L.hc_attn_read, L.attn_norm, c.cur, N_EMBD, RMS_EPS, xqa, xda);
                    k_hc_read<<<T, 256, 0, s>>>(c.S, L.hc_moe_read, L.pre_exp_norm, c.sc, N_EMBD, RMS_EPS, xqm, xdm);
                    mark(c, "k_hc_read");
                }
                if (L.router_h) {
                    gemv16(s, L.router_h, N_EMBD, c.sc, N_EMBD, c.rlog, N_EXPERT, N_EXPERT, N_EMBD, T);
                    mark(c, "gemv16:L.router");
                } else {
                    gemv32(s, L.router, N_EMBD, c.sc, N_EMBD, c.rlog, N_EXPERT, N_EXPERT, N_EMBD, T);
                    mark(c, "gemv32:L.router");
                }
                gemv_i8<false>(s, L.lat_down, c.sc, N_EMBD, c.latent, LATENT, LATENT, N_EMBD, T, fq ? c.xq2 : c.xq, fq ? c.xd2 : c.xd, fq);
                mark(c, "gemv:L.lat_down");
                if (c.idx == 0) {
                    k_route_publish<<<1, 256, 0, s>>>(c.rlog, L.probs_b, c.latent, T, c.ids, c.wts, r_ids_, r_wts_, r_lat_, r_flag_, epA[(size_t) il]);
                    mark(c, "k_route_publish");
                } else {
                    k_route_fast<<<T, 32, 0, s>>>(c.rlog, L.probs_b, c.ids, c.wts);
                    mark(c, "k_route");
                }
                if (fcost[(size_t) il].fetch > 0) {   // from here on this card also brings some of the missing experts, beside its other work
                    CK(cudaEventRecord(c.froute, s)); CK(cudaStreamWaitEvent(c.fst, c.froute, 0));
                    k_fetch<<<FETCH_BLOCKS, 256, 0, c.fst>>>(c.ids, T, L.hsl, hpool_, (size_t) xs_[il].lay.bytes(), fcost[(size_t) il], c.idx, c.fstage, (size_t) max_units_, c.fslot);
                    CK(cudaEventRecord(c.fdone, c.fst));
                }
                if (c.n_slots > 0) {
                    const ExpLayout& xl = xs_[il].lay;
                    if (xl.mx4c_down && xl.up == EF_MXFP4) {
                        if (exp_ldcs) k_exp_up_mx4c<true><<<FF_EXP / 32, 256, 0, s>>>(c.pool, L.slot, c.ids, c.wts, T, c.latent, c.exp_mx4c, c.partA + N_EMBD, XW_A, 0);
                        else          k_exp_up_mx4c<false><<<FF_EXP / 32, 256, 0, s>>>(c.pool, L.slot, c.ids, c.wts, T, c.latent, c.exp_mx4c, c.partA + N_EMBD, XW_A, 0);
                        mark(c, "k_exp_up_mx4c");
                        k_exp_down_mx4c<<<dim3(3, 28), 256, 0, s>>>(c.pool, (size_t) xl.dn_off(), c.exp_mx4c, c.partA + N_EMBD, XW_A);
                        mark(c, "k_exp_down_mx4c");
                    } else {
                        NC_FMT(xl.up, (exp_up<F>(s, exp_ldcs, exp_dedup, c.pool, L.slot, c.ids, T, c.latent, c.hq, c.hd)));
                        mark(c, "k_exp_up");
                        NC_FMT(xl.down, (exp_down<F>(s, exp_ldcs, exp_dedup, c.pool, (size_t) xl.dn_off(), L.slot, c.ids, c.wts, T, c.hq, c.hd, c.partA + N_EMBD, XW_A)));
                        mark(c, "k_exp_down");
                    }
                } else {
                    CK(cudaMemsetAsync(c.partA, 0, sizeof(float) * T * XW_A, s));
                }
            } else {
                if (pend_w) {
                    k_hc_write_read<<<T, 256, 0, s>>>(c.S, pend_mix[c.idx], pend_ww[c.idx], pend_u[c.idx], pend_ldu,
                                                      L.hc_attn_read, L.attn_norm, c.cur, N_EMBD, RMS_EPS, xqa, xda);
                    mark(c, "k_hc_wr");
                } else {
                    k_hc_read<<<T, 256, 0, s>>>(c.S, L.hc_attn_read, L.attn_norm, c.cur, N_EMBD, RMS_EPS, xqa, xda);
                    mark(c, "k_hc_read");
                }
            }
            if (mx == MIX_GDP) {
                gemv_i8<false>(s, L.gproj, c.cur, N_EMBD, c.proj, L.gproj_rows, L.gproj_rows, N_EMBD, T, c.xq, c.xd, fq);
                mark(c, "gemv:L.gproj");
                GdpArgs ga;
                ga.proj = c.proj; ga.ldp = L.gproj_rows; ga.conv_w = L.conv_w; ga.conv_hist = L.conv_hist; ga.state_hist = L.state_hist;
                ga.row_in = rows ? 0 : gdp_row_;
                ga.seg = rows ? c.rmeta + 2 * MAXT : nullptr; ga.sstate = L.sstate; ga.sconv = L.sconv;
                ga.a = L.ssm_a; ga.dt_b = L.dt_b; ga.norm = L.ssm_norm; ga.out = c.gout; ga.ldo = c.HL * GDP_V; ga.HL = c.HL; ga.T = T;
                ga.xq = fq ? c.xq : nullptr; ga.xd = fq ? c.xd : nullptr;
                k_gdp<<<c.HL, 256, 0, s>>>(ga);
                mark(c, "k_gdp");
                gemv_i8<false>(s, L.gwo, c.gout, c.HL * GDP_V, c.partA, XW_A, N_EMBD, c.HL * GDP_V, T, c.xq, c.xd, fq);
                mark(c, "gemv:L.gwo");
            } else if (L.owner >= 0 && L.owner != c.idx) {
                CK(cudaMemset2DAsync(c.partA, sizeof(float) * XW_A, 0, sizeof(float) * N_EMBD, T, s));
            } else {
                const int qw = L.mq_h * MQA_D;
                gemv_i8<false>(s, L.mproj, c.cur, N_EMBD, c.proj, L.mproj_rows, L.mproj_rows, N_EMBD, T, c.xq, c.xd, fq);
                mark(c, "gemv:L.mproj");
                k_ln_rows<<<T, 128, 0, s>>>(c.proj + qw + 2 * MQA_D, L.mproj_rows, L.ik_w, L.ik_b, c.ikn, IDX_D, IDX_D, LN_EPS);
                mark(c, "k_ln_rows");
                KvMap km = kvm(c, 0, pos0, rows ? c.rmeta : nullptr, L);
                if (bank_pages_>c.bank.hot_pages) km.bank.sparse=c.sparse;
                k_kv_append<<<T, 256, 0, s>>>(c.proj, L.mproj_rows, qw, c.ikn, L.kc, L.vc, L.ic, km);
                mark(c, "k_kv_append");
                const int n_last = maxn;
                const int* sel = nullptr;
                if (n_last > IDX_TOPK) {
                    k_ln_rows<<<T, 256, 0, s>>>(c.cur, N_EMBD, L.iq_w, L.iq_b, c.iqn, N_EMBD, N_EMBD, LN_EPS, xqm, xdm);
                    mark(c, "k_ln_rows");
                    gemv_i8<false>(s, L.iqb, c.iqn, N_EMBD, c.iq, IDX_H * IDX_D, IDX_H * IDX_D, N_EMBD, T, fq ? c.xq2 : c.xq, fq ? c.xd2 : c.xd, fq);
                    mark(c, "gemv:L.iqb");
                    gemv32(s, L.iproj, N_EMBD, c.cur, N_EMBD, c.iw, IDX_H, IDX_H, N_EMBD, T);
                    mark(c, "gemv32:L.iproj");
                    idx_scores_run(s, c.iq, c.iw, IDX_H, 1.0f / sqrtf((float) (IDX_H * IDX_D)), L.ic, c.isc, o_.ctx, km, n_last, T, same_sl);
                    mark(c, "k_idx_scores");
                    idx_topk_run(c, s, c.isc, o_.ctx, c.isel, pos0, km.rpos, n_last, T);
                    mark(c, "k_idx_topk");
                    sel = c.isel;
                }
                const int nch = sel ? IDX_TOPK / ATT_CH : (n_last + ATT_CH - 1) / ATT_CH;
                if (!sel && nch > IDX_TOPK / ATT_CH) throw std::runtime_error("attention chunks");
                attn_part(L.mq_h, dim3((unsigned) nch, (unsigned) T), s, c.proj, L.mproj_rows, L.kc, L.vc, sel, km, c.pm, c.pl, c.po, nch);
                mark(c, "k_attn_part");
                k_attn_merge<<<dim3((unsigned) L.mq_h, (unsigned) T), 256, 0, s>>>(c.pm, c.pl, c.po, c.att, nch, L.mq_h, fq ? c.xq : nullptr, fq ? c.xd : nullptr);
                mark(c, "k_attn_merge");
                gemv_i8<false>(s, L.mwo, c.att, qw, c.partA, XW_A, N_EMBD, qw, T, c.xq, c.xd, fq);
                mark(c, "gemv:L.mwo");
            }
        }
        pend_w = false;
        // all-reduce A: [mixer 3072 | routed latent 768 (+ CPU)]
        auto fetched = [&](Card& c) {   // the fetched experts' share
            const ExpLayout& xl = xs_[il].lay; cudaStream_t s = c.st;
            CK(cudaStreamWaitEvent(s, c.fdone, 0));
            mark(c, "wait for k_fetch");
            if (xl.mx4c_down && xl.up == EF_MXFP4) {
                k_exp_up_mx4c<true><<<FF_EXP / 32, 256, 0, s>>>(c.fstage, c.fslot, c.ids, c.wts, T, c.latent, c.exp_mx4c, c.partA + N_EMBD, XW_A, 1);
                k_exp_down_mx4c<<<dim3(3, 28), 256, 0, s>>>(c.fstage, (size_t) xl.dn_off(), c.exp_mx4c, c.partA + N_EMBD, XW_A);
            } else {
                NC_FMT(xl.up, (exp_up<F>(s, exp_ldcs, exp_dedup, c.fstage, c.fslot, c.ids, T, c.latent, c.hq, c.hd)));
                NC_FMT(xl.down, (exp_down<F>(s, exp_ldcs, exp_dedup, c.fstage, (size_t) xl.dn_off(), c.fslot, c.ids, c.wts, T, c.hq, c.hd, c.partA + N_EMBD, XW_A, 1)));
            }
            mark(c, "fetched experts");
        };
        for (auto& c : cards_) {
            CK(cudaSetDevice(c.dev));
            if (late) continue;   // one card: the mixer's part is complete, the routed sum comes later
            if (fcost[(size_t) il].fetch > 0) fetched(c);
            const int slot = (int) (epA[(size_t) il] % NSLOT);
            Xchg Xd; Xd.buf = xbuf_; Xd.flag = xflag_; Xd.xcap = xcap_;
            const int W = ff == FFN_MOE ? nA : N_EMBD;
            if (fx && G_ == 3) {
                if (ff == FFN_MOE)
                    k_x_three<XW_A, XW_A, true><<<1, XW_A/4, 0, c.st>>>(Xd, slot, c.idx, c.partA, c.sumA, T, epA[(size_t) il]);
                else
                    k_x_three<N_EMBD, XW_A, false><<<1, N_EMBD/4, 0, c.st>>>(Xd, slot, c.idx, c.partA, c.sumA, T, epA[(size_t) il]);
                mark(c, "k_x_get_A");
            } else if (fx) {
                k_x_put_get<<<1, 1024, 0, c.st>>>(Xd, slot, G_, c.idx, c.partA, XW_A, c.sumA, XW_A, W, T, N_EMBD, ff == FFN_MOE ? LATENT : 0, epA[(size_t) il]);
                mark(c, "k_x_get_A");
            } else {
                k_x_put<<<1, 1024, 0, c.st>>>(Xd, slot, c.idx, c.partA, XW_A, W, T, epA[(size_t) il]);
                mark(c, "k_x_put_A");
                k_x_get<<<(T * W / 4 + 255) / 256, 256, 0, c.st>>>(Xd, slot, G_, c.idx, c.partA, XW_A, c.sumA, XW_A, W, T, N_EMBD, ff == FFN_MOE ? LATENT : 0,
                                             epA[(size_t) il]);
                mark(c, "k_x_get_A");
            }
        }
        for (auto& c : cards_) {
            CK(cudaSetDevice(c.dev));
            Layer& L = c.L[(size_t) il];
            cudaStream_t s = c.st;
            const float* mixed = late ? c.partA : c.sumA;
            if (ff == FFN_NONE) {
                if (fuse_hc && il + 1 < N_LAYER) {
                    pend_mix[c.idx] = L.hc_attn_mix; pend_ww[c.idx] = L.hc_attn_write; pend_u[c.idx] = mixed;
                } else {
                    k_hc_write<<<(T * N_EMBD / 4 + 255) / 256, 256, 0, s>>>(c.S, L.hc_attn_mix, L.hc_attn_write, mixed, XW_A, N_EMBD, T);
                    mark(c, "k_hc_write");
                }
                continue;
            }
            if (fuse_hc) {
                k_hc_write_read<<<T, 256, 0, s>>>(c.S, L.hc_attn_mix, L.hc_attn_write, mixed, XW_A,
                                                  L.hc_ffn_read, L.ffn_norm, c.xf, N_EMBD, RMS_EPS, fq ? c.xq : nullptr, fq ? c.xd : nullptr);
                mark(c, "k_hc_wr");
            } else {
                k_hc_write<<<(T * N_EMBD / 4 + 255) / 256, 256, 0, s>>>(c.S, L.hc_attn_mix, L.hc_attn_write, c.sumA, XW_A, N_EMBD, T);
                k_hc_read<<<T, 256, 0, s>>>(c.S, L.hc_ffn_read, L.ffn_norm, c.xf, N_EMBD, RMS_EPS, fq ? c.xq : nullptr, fq ? c.xd : nullptr);
                mark(c, "k_hc_write");
            }
            if (ff == FFN_DENSE) {
                gemv_i8<false, true>(s, L.up, c.xf, N_EMBD, c.ffh, L.up_rows, L.up_rows, N_EMBD, T, c.xq, c.xd, fq);
                mark(c, "gemv:L.up");
                gemv_i8<false>(s, L.down, c.ffh, L.up_rows, c.partB, N_EMBD, N_EMBD, L.up_rows, T, c.xq, c.xd);
                mark(c, "gemv:L.down");
            } else {
                gemv_i8<false, true>(s, L.sh_up, c.xf, N_EMBD, c.ffh, L.sh_rows, L.sh_rows, N_EMBD, T, c.xq, c.xd, fq);
                mark(c, "gemv:L.sh_up");
                gemv_i8<false>(s, L.sh_down, c.ffh, L.sh_rows, c.partB, N_EMBD, N_EMBD, L.sh_rows, T, c.xq, c.xd);
                mark(c, "gemv:L.sh_down");
                if (late) {
                    if (fcost[(size_t) il].fetch > 0) fetched(c);
                    Xchg Xd; Xd.buf = xbuf_; Xd.flag = xflag_; Xd.xcap = xcap_;
                    k_x_get<<<(T * LATENT / 4 + 255) / 256, 256, 0, s>>>(Xd, (int) (epA[(size_t) il] % NSLOT), 1, 0, c.partA + N_EMBD, XW_A, c.sumA + N_EMBD, XW_A, LATENT, T, 0, LATENT, epA[(size_t) il]);
                    mark(c, "routed sum");
                }
                k_rms_rows_strided<<<T, 256, 0, s>>>(c.sumA + N_EMBD, XW_A, L.routed_norm, c.lnorm, LATENT, RMS_EPS, fq ? c.xq2 : nullptr, fq ? c.xd2 : nullptr);
                mark(c, "k_rms_rows_strided");
                gemv_i8<true>(s, L.lat_up, c.lnorm, LATENT, c.partB + L.lu_r0, N_EMBD, L.lu_r1 - L.lu_r0, LATENT, T, fq ? c.xq2 : c.xq, fq ? c.xd2 : c.xd, fq);
                mark(c, "gemv:L.lat_up");
            }
        }
        if (ff == FFN_NONE) {
            if (fuse_hc && il + 1 < N_LAYER) { pend_w = true; pend_ldu = XW_A; }
            continue;
        }
        for (auto& c : cards_) {
            CK(cudaSetDevice(c.dev));
            const int slot = (int) (epB[(size_t) il] % NSLOT);
            Xchg Xd; Xd.buf = xbuf_; Xd.flag = xflag_; Xd.xcap = xcap_;
            if (late) {
            } else if (fx && G_ == 3) {
                k_x_three<N_EMBD, N_EMBD, false><<<1, N_EMBD/4, 0, c.st>>>(Xd, slot, c.idx, c.partB, c.sumB, T, epB[(size_t) il]);
                mark(c, "k_x_get_B");
            } else if (fx) {
                k_x_put_get<<<1, 1024, 0, c.st>>>(Xd, slot, G_, c.idx, c.partB, N_EMBD, c.sumB, N_EMBD, N_EMBD, T, 0, 0, epB[(size_t) il]);
                mark(c, "k_x_get_B");
            } else {
                k_x_put<<<1, 1024, 0, c.st>>>(Xd, slot, c.idx, c.partB, N_EMBD, N_EMBD, T, epB[(size_t) il]);
                mark(c, "k_x_put");
                k_x_get<<<(T * N_EMBD / 4 + 255) / 256, 256, 0, c.st>>>(Xd, slot, G_, c.idx, c.partB, N_EMBD, c.sumB, N_EMBD, N_EMBD, T, 0, 0, epB[(size_t) il]);
                mark(c, "k_x_get_B");
            }
            Layer& L = c.L[(size_t) il];
            if (fuse_hc) {
                pend_mix[c.idx] = L.hc_ffn_mix; pend_ww[c.idx] = L.hc_ffn_write; pend_u[c.idx] = late ? c.partB : c.sumB;
            } else {
                k_hc_write<<<(T * N_EMBD / 4 + 255) / 256, 256, 0, c.st>>>(c.S, L.hc_ffn_mix, L.hc_ffn_write, c.sumB, N_EMBD, N_EMBD, T);
                mark(c, "k_hc_write");
            }
        }
        if (fuse_hc) { pend_w = true; pend_ldu = N_EMBD; }
        if (!o_.dump_layers.empty() && dump_first_) {
            Card& c = cards_[0];
            CK(cudaSetDevice(c.dev));
            for (auto& cc : cards_) { CK(cudaSetDevice(cc.dev)); CK(cudaStreamSynchronize(cc.st)); }
            CK(cudaSetDevice(c.dev));
            std::vector<float> a((size_t) T * XW_A), b((size_t) T * N_EMBD), st((size_t) T * 3 * N_EMBD);
            CK(cudaMemcpy(a.data(), c.sumA, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), c.sumB, b.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(st.data(), c.S, st.size() * 4, cudaMemcpyDeviceToHost));
            std::ofstream f(o_.dump_layers, std::ios::binary | std::ios::app);
            f.write((const char*) a.data(), a.size() * 4); f.write((const char*) b.data(), b.size() * 4); f.write((const char*) st.data(), st.size() * 4);
        }
    }
    dump_first_ = false;
    const uint32_t gs_ep = rsmp ? ++gs_ep_ : 0u;
    RowSmpArr rsa{};
    if (rsmp) for (int t = 0; t < T; ++t) rsa.r[t] = rsmp[t];
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        if (pend_w) {
            k_hc_write_read<<<T, 256, 0, c.st>>>(c.S, pend_mix[c.idx], pend_ww[c.idx], pend_u[c.idx], pend_ldu,
                                                 c.hc_head, c.out_norm, c.cur, N_EMBD, RMS_EPS, fq ? c.xq : nullptr, fq ? c.xd : nullptr);
            mark(c, "k_hc_wr");
        } else {
            k_hc_read<<<T, 256, 0, c.st>>>(c.S, c.hc_head, c.out_norm, c.cur, N_EMBD, RMS_EPS, fq ? c.xq : nullptr, fq ? c.xd : nullptr);
            mark(c, "k_hc_read");
        }
        gemv_i8<false>(c.st, c.outw, c.cur, N_EMBD, c.logits, c.out_rows, c.out_rows, N_EMBD, T, c.xq, c.xd, fq);
        mark(c, "gemv:output");
        if (c.idx == 0 && mtp_.on) CK(cudaMemcpyAsync(mtp_.hb, c.cur, sizeof(float) * T * N_EMBD, cudaMemcpyDeviceToDevice, c.st));
        if (rsmp) {
            k_gsmp_p1<<<dim3(GSMP_G, (unsigned) T), 256, 0, c.st>>>(c.logits, c.out_rows, c.out_rows, c.out_r0, c.gs_bmax, c.gs_bidx);
            k_gsmp_card_p1<<<1, 256, 0, c.st>>>(c.gs_bmax, c.gs_bidx, T, G_, c.idx, gs_ep, gs_host_, c.gs_glmax, c.gs_gamax);
            k_gsmp_p2_multi<<<dim3(GSMP_G, (unsigned) T), 256, 0, c.st>>>(c.logits, c.out_rows, c.out_rows, c.out_r0, rsa, c.gs_glmax, c.gs_gamax, c.gs_gmax, c.gs_gidx);
            k_gsmp_card_p2<<<1, 256, 0, c.st>>>(c.gs_gmax, c.gs_gidx, T, c.idx, gs_host_);
            mark(c, "k_gsmp");
        } else {
            CK(cudaMemcpy2DAsync(h_logits_ + c.out_r0, sizeof(float) * N_VOCAB, c.logits, sizeof(float) * c.out_rows,
                                 sizeof(float) * c.out_rows, T, cudaMemcpyDeviceToHost, c.st));
        }
    }
    launched();
    const double t_enq = now_s();
    for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
    if (rsmp) {
        for (int t = 0; t < T; ++t) {
            float bm = -INFINITY, gm = -INFINITY;
            int bmi = 0x7fffffff, gmi = 0x7fffffff;
            for (int g = 0; g < G_; ++g) {
                const float cm = gs_host_->cmax[g][t]; const int ci = gs_host_->cidx[g][t];
                if (cm > bm || (cm == bm && ci < bmi)) { bm = cm; bmi = ci; }
                const float cg = gs_host_->gmax[g][t]; const int gi = gs_host_->gidx[g][t];
                if (cg > gm || (cg == gm && gi < gmi)) { gm = cg; gmi = gi; }
            }
            const bool ok_m = std::isfinite(bm) && bmi >= 0 && bmi < N_VOCAB;
            const bool do_g = (!rsmp[t].greedy && rsmp[t].temp > 0.f);
            if (!ok_m) { gtoks[t] = 0; gbad[t] = 1; }
            else if (!do_g) { gtoks[t] = bmi; gbad[t] = 0; }
            else if (gmi == 0x7fffffff) { gtoks[t] = bmi; gbad[t] = 1; }
            else { gtoks[t] = gmi; gbad[t] = 0; }
        }
    }
    t_enqueue += t_enq - t_fwd0;
    if (prof_) {
        CK(cudaSetDevice(cards_[(size_t) prof_card_].dev));
        for (int i = 1; i < n_ev_; ++i) { float ms = 0; CK(cudaEventElapsedTime(&ms, ev_[(size_t) i - 1], ev_[(size_t) i])); prof_ms_[ev_lab_[(size_t) i]] += ms; prof_n_[ev_lab_[(size_t) i]]++; }
    }
    t_forward += now_s() - t_fwd0;
    ++n_fwd; n_fwd_rows += T;
    while (cpu_q_done_.load(std::memory_order_acquire) != cpu_q_n_.load()) _mm_pause();
    pos_ = pos0 + T;
    gdp_row_ = T - 1; hb_last_ = T - 1; last_T_ = T; last_pos0_ = pos0;
}


// ------------------------------------------------------------------------------------------------------------------ MTP
// a GGUF Q8_0 matrix (34-byte blocks: fp16 d + 32 int8) appended as int8 rows + fp16 scales
static void q8_append(const HostMat& m, std::vector<int8_t>& q, std::vector<__half>& d) {
    if (m.type != GGUF_Q8_0) throw std::runtime_error("expected a Q8_0 matrix");
    const size_t nb = (size_t) m.cols / 32, q0 = q.size(), d0 = d.size();
    q.resize(q0 + (size_t) m.rows * m.cols); d.resize(d0 + (size_t) m.rows * nb);
    for (int64_t r = 0; r < m.rows; ++r) {
        const uint8_t* row = m.p + (size_t) r * m.row_bytes;
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(&d[d0 + (size_t) r * nb + b], row + b * 34, 2);
            std::memcpy(&q[q0 + ((size_t) r * nb + b) * 32], row + b * 34 + 2, 32);
        }
    }
}
static Mat up_q8(Card& c, const std::vector<HostMat>& parts) {
    std::vector<int8_t> q; std::vector<__half> d;
    for (const HostMat& m : parts) { if (m.cols != parts[0].cols) throw std::runtime_error("q8 concat cols"); q8_append(m, q, d); }
    Mat r; r.ld = (int) parts[0].cols; r.rows = q.size() / (size_t) r.ld;
    if (dense_s8() && r.ld % 128 == 0) { r.g = c.up_vec(q8_group128(q, d, r.ld)); r.gl = (int) ((r.rows + 127) & ~(size_t) 127); }
    r.q = c.up_vec(q); r.d = c.up_vec(d);
    return r;
}

void Engine::load_mtp(Card& c) {
    const ModelFile& g = *mg_;
    const std::string p = "blk." + std::to_string(N_LAYER) + ".";
    Mtp& m = mtp_; Layer& L = m.L;
    m.enorm = c.up_vec(f32_vec(g, p + "nextn.enorm.weight"));
    m.hnorm = c.up_vec(f32_vec(g, p + "nextn.hnorm.weight"));
    m.head_norm = c.up_vec(f32_vec(g, p + "nextn.shared_head_norm.weight"));
    m.eh = up_q8(c, {hm(g, p + "nextn.eh_proj.weight")});
    L.mix = MIX_MQA; L.ffn = FFN_MOE; L.owner = c.idx;
    L.attn_norm = c.up_vec(f32_vec(g, p + "attn_norm.weight"));
    L.mproj = up_q8(c, {hm(g, p + "attn_q.weight"), hm(g, p + "attn_k.weight"), hm(g, p + "attn_v.weight"), hm(g, p + "indexer.attn_k.weight")});
    L.mproj_rows = (int) L.mproj.rows;
    if (L.mproj_rows != MQA_H * MQA_D + 2 * MQA_D + IDX_D) throw std::runtime_error("MTP attention geometry");
    L.iqb = up_q8(c, {hm(g, p + "indexer.attn_q_b.weight")});
    L.ik_w = c.up_vec(f32_vec(g, p + "indexer.k_norm.weight")); L.ik_b = c.up_vec(f32_vec(g, p + "indexer.k_norm.bias"));
    L.iq_w = c.up_vec(f32_vec(g, p + "indexer.q_norm.weight")); L.iq_b = c.up_vec(f32_vec(g, p + "indexer.q_norm.bias"));
    L.iproj = c.up_vec(f32_vec(g, p + "indexer.proj.weight"));
    L.mwo = up_q8(c, {hm(g, p + "attn_output.weight")});
    alloc_kv(c, L);
    L.ffn_norm = c.up_vec(f32_vec(g, p + "ffn_norm.weight"));
    L.pre_exp_norm = c.up_vec(f32_vec(g, p + "ffn_pre_exp_norm.weight"));
    {
        static const bool router_f32 = std::getenv("NC_ROUTER_F32") && std::atoi(std::getenv("NC_ROUTER_F32")) != 0;
        const std::vector<float> rv = f32_vec(g, p + "ffn_gate_inp.weight");
        if (router_f32) {
            L.router = c.up_vec(rv);
        } else {
            std::vector<__half> rh(rv.size());
            for (size_t i = 0; i < rv.size(); ++i) rh[i] = __float2half(rv[i]);
            L.router_h = c.up_vec(rh);
        }
    }
    L.probs_b = c.up_vec(f32_vec(g, p + "exp_probs_b.bias"));
    L.routed_norm = c.up_vec(f32_vec(g, p + "ffn_routed_norm.weight"));
    L.lat_down = up_q8(c, {hm(g, p + "ffn_latent_down.weight")});
    L.sh_up = up_q8(c, {hm(g, p + "ffn_up_shexp.weight")});
    L.sh_down = up_q8(c, {hm(g, p + "ffn_down_shexp.weight")});
    L.lat_up = up_q8(c, {hm(g, p + "ffn_latent_up.weight")});
    L.sh_rows = FF_SHARED; L.lu_r0 = 0; L.lu_r1 = N_EMBD;
    {
        ExpSrc x; x.init(g, p); m.lay = x.lay;
        const int u = x.lay.units();
        std::vector<int> id(N_EXPERT); for (int e = 0; e < N_EXPERT; ++e) id[(size_t) e] = e * u;
        L.slot = c.up_vec(id);
        m.pool = c.alloc<uint8_t>((size_t) N_EXPERT * u * UNIT);
        std::vector<uint8_t> stage((size_t) u * UNIT);
        for (int e = 0; e < N_EXPERT; ++e) {
            x.repack(e, stage.data());
            CK(cudaMemcpy(m.pool + (size_t) e * u * UNIT, stage.data(), (size_t) x.lay.bytes(), cudaMemcpyHostToDevice));
        }
    }
    const size_t T = MAXT;
    m.ehin = c.alloc<float>(T * 2 * N_EMBD); m.x = c.alloc<float>(T * N_EMBD); m.res = c.alloc<float>(T * N_EMBD);
    m.out = c.alloc<float>(T * N_EMBD); m.hout = c.alloc<float>(T * N_EMBD); m.lat = c.alloc<float>(T * LATENT);
    m.hb = c.alloc<float>(T * N_EMBD);
    m.tok = c.alloc<int>(2 * T); m.dtok = c.alloc<int>(T * T); m.bad = c.alloc<int>(T * T);
    m.p = c.alloc<float>(T); CK(cudaHostAlloc((void**) &m.h_p, sizeof(float) * T, cudaHostAllocPortable));
    m.dlog = c.alloc<float>(T * (size_t) o_.draft_vocab);
    m.hg = c.alloc<float>(T * N_EMBD); m.hg2 = c.alloc<float>(T * N_EMBD);
    m.rmeta = c.alloc<int>(2 * MAXT * (MAXT + 1));
    m.gs_esum = c.alloc<float>(T * GSMP_G);
    m.gs_dst_idx = c.alloc<int>(T);
    CK(cudaHostAlloc((void**) &m.h_dst_idx, sizeof(int) * T, cudaHostAllocPortable));
    if (S_ > 1) { m.hbs = c.alloc<float>((size_t) S_ * T * N_EMBD); CK(cudaMemset(m.hbs, 0, sizeof(float) * (size_t) S_ * T * N_EMBD)); }
    if (o_.draft_vocab > c.out_rows || c.out_r0 != 0) throw std::runtime_error("draft vocab exceeds card 0's output rows");
    static const bool want_few = !std::getenv("NC_DRAFT_MXFP4") || std::atoi(std::getenv("NC_DRAFT_MXFP4")) != 0;
    if (want_few && ((c.outw.q && c.outw.d) || c.outw.pk.n)) {
        // Quantize first draft_vocab rows of Q8_0 output head to standard OCP MXFP4 (E2M1 + UE8M0) for 2x faster draft head.
        const size_t N = (size_t) o_.draft_vocab, K = (size_t) N_EMBD, NB = K / 32, NS = N * NB;
        std::vector<int8_t> hq(N * K);
        std::vector<__half> hd(NS);
        if (c.outw.pk.n) {
            std::vector<float> v; gather(hm(g_, "output.weight"), range_rows(0, o_.draft_vocab), 0, N_EMBD, v);
            quant_q8(v, N_EMBD, hq, hd);
        } else {
            CK(cudaMemcpy(hq.data(), c.outw.q, hq.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hd.data(), c.outw.d, hd.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        }
        std::vector<uint8_t> hw(N * K / 2), hs(NS);
        static constexpr float E2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        static constexpr float MID[7]  = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
#pragma omp parallel for schedule(static)
        for (long long bi = 0; bi < (long long) NS; ++bi) {
            const int8_t* q = hq.data() + (size_t) bi * 32;
            const float unit = __half2float(hd[(size_t) bi]);
            int mxq = 0;
            for (int k = 0; k < 32; ++k) { int a = std::abs((int) q[k]); if (a > mxq) mxq = a; }
            const float amax = (float) mxq * std::fabs(unit);
            if (amax == 0.f) { std::memset(hw.data() + (size_t) bi * 16, 0, 16); hs[(size_t) bi] = 1; continue; }
            int e0 = std::clamp((int) std::ceil(std::log2(amax / 6.f)), -125, 120);
            auto fit = [&](int e, uint8_t* outc) -> float {
                const float inv = unit * std::ldexp(1.f, -e);
                float sse = 0.f;
                for (int k = 0; k < 32; ++k) {
                    const float v = (float) q[k] * inv, av = std::fabs(v);
                    uint8_t c4 = 0;
                    for (int h = 0; h < 7; ++h) c4 += (av > MID[h]);
                    const float df = av - E2M1[c4];
                    sse += df * df;
                    outc[k] = (uint8_t) (c4 | (v < 0.f ? 8u : 0u));
                }
                return sse * std::ldexp(1.f, 2 * e);
            };
            uint8_t ca[32], cb[32];
            const float sa = fit(e0 - 1, ca), sb = fit(e0, cb);
            const uint8_t* best = sa < sb ? ca : cb;
            const int eb = sa < sb ? (e0 - 1) : e0;
            uint8_t* dst = hw.data() + (size_t) bi * 16;
            for (int i = 0; i < 16; ++i) dst[i] = (uint8_t) (best[i] | (best[i + 16] << 4));
            hs[(size_t) bi] = (uint8_t) (eb + 127);
        }
        m.few_w = c.alloc<uint8_t>(hw.size());
        m.few_s = c.alloc<uint8_t>(hs.size());
        CK(cudaMemcpy(m.few_w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(m.few_s, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        m.few_ok = true;
        // Quick 32-row self-check against Q8_0
        std::vector<float> hx(K), yref(32, 0.f), ygot(32, 0.f);
        for (size_t k = 0; k < K; ++k) hx[k] = ((float) ((k * 97 + 13) % 251) - 125.f) / 128.f;
        for (int r = 0; r < 32; ++r)
            for (size_t b = 0; b < NB; ++b) {
                const float sc = __half2float(hd[(size_t) r * NB + b]);
                float s = 0.f;
                for (int k = 0; k < 32; ++k) s += (float) hq[((size_t) r * NB + b) * 32 + k] * hx[b * 32 + k];
                yref[r] += s * sc;
            }
        float* dx = c.alloc<float>(K); float* dy = c.alloc<float>(32);
        CK(cudaMemcpyAsync(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice, c.st));
        gemv_mx4_i8(c.st, m.few_w, m.few_s, dx, (int) K, dy, 32, 32, (int) K, 1, c.xq, c.xd);
        CK(cudaMemcpyAsync(ygot.data(), dy, 32 * sizeof(float), cudaMemcpyDeviceToHost, c.st));
        CK(cudaStreamSynchronize(c.st));
        cudaFree(dx); cudaFree(dy);
        double dot = 0, nr = 0, ng = 0, err = 0;
        for (int r = 0; r < 32; ++r) { dot += yref[r] * ygot[r]; nr += yref[r] * yref[r]; ng += ygot[r] * ygot[r]; double df = yref[r] - ygot[r]; err += df * df; }
        std::fprintf(stderr, "INFO draft MXFP4 head: %zu rows (%.1f MiB VRAM), self-check cos=%.6f rel_l2=%.4f\n",
                     N, (hw.size() + hs.size()) / 1048576.0, dot / std::max(1e-12, std::sqrt(nr * ng)), std::sqrt(err / std::max(1e-12, nr)));
    }
    m.on = true;
    std::fprintf(stderr, "INFO MTP head on card %d: %d experts in VRAM, draft vocab %d\n", c.idx, N_EXPERT, o_.draft_vocab);
}

// one MTP pass over T rows on card 0 (tokens in mtp_.tok, hidden rows hsrc): fills the MTP KV at pos0.., leaves the
// output hidden in mtp_.hout
void Engine::mtp_forward(int T, KvMap km, int maxn, const float* hsrc, int ldh) {
    Card& c = cards_[0]; Mtp& m = mtp_; Layer& L = m.L;
    if (bank_pages_>c.bank.hot_pages) km.bank.sparse=c.sparse;
    km.kq = L.kq; km.vq = L.vq; km.iq8 = L.iq8; km.kd = L.kd; km.vd = L.vd; km.idd = L.idd;
    cudaStream_t s = c.st;
    static const bool fuse_qx = !std::getenv("NC_FUSE_QX") || std::atoi(std::getenv("NC_FUSE_QX")) != 0;
    static const bool old_gemv_d = std::getenv("NC_OLD_GEMV") != nullptr && std::atoi(std::getenv("NC_OLD_GEMV")) != 0;
    static const bool exp_ldcs = !std::getenv("NC_EXP_LDCS") || std::atoi(std::getenv("NC_EXP_LDCS")) != 0;
    static const bool exp_dedup = !std::getenv("NC_EXP_DEDUP") || std::atoi(std::getenv("NC_EXP_DEDUP")) != 0;
    const bool fq = fuse_qx && !old_gemv_d && T <= 8;
    k_embed_rows<<<T, 256, 0, s>>>(h_tok_, m.tok, c.xf, N_EMBD, vis_arena_);
    k_rms_rows2<<<T, 256, 0, s>>>(c.xf, N_EMBD, m.enorm, m.ehin, 2 * N_EMBD, N_EMBD, RMS_EPS, fq ? c.xq : nullptr, fq ? c.xd : nullptr);
    k_rms_rows2<<<T, 256, 0, s>>>(hsrc, ldh, m.hnorm, m.ehin + N_EMBD, 2 * N_EMBD, N_EMBD, RMS_EPS, fq ? c.xq + N_EMBD : nullptr, fq ? c.xd + (N_EMBD >> 5) : nullptr);
    gemv_i8<false>(s, m.eh, m.ehin, 2 * N_EMBD, m.x, N_EMBD, N_EMBD, 2 * N_EMBD, T, c.xq, c.xd, fq);
    k_rms_rows2<<<T, 256, 0, s>>>(m.x, N_EMBD, L.attn_norm, c.cur, N_EMBD, N_EMBD, RMS_EPS, fq ? c.xq : nullptr, fq ? c.xd : nullptr);
    // attention (as a trunk MQA layer on its owner)
    const int qw = MQA_H * MQA_D;
    gemv_i8<false>(s, L.mproj, c.cur, N_EMBD, c.proj, L.mproj_rows, L.mproj_rows, N_EMBD, T, c.xq, c.xd, fq);
    k_ln_rows<<<T, 128, 0, s>>>(c.proj + qw + 2 * MQA_D, L.mproj_rows, L.ik_w, L.ik_b, c.ikn, IDX_D, IDX_D, LN_EPS);
    k_kv_append<<<T, 256, 0, s>>>(c.proj, L.mproj_rows, qw, c.ikn, L.kc, L.vc, L.ic, km);
    const int n_last = maxn;
    const int* sel = nullptr;
    if (n_last > IDX_TOPK) {
        k_ln_rows<<<T, 256, 0, s>>>(c.cur, N_EMBD, L.iq_w, L.iq_b, c.iqn, N_EMBD, N_EMBD, LN_EPS, fq ? c.xq2 : nullptr, fq ? c.xd2 : nullptr);
        gemv_i8<false>(s, L.iqb, c.iqn, N_EMBD, c.iq, IDX_H * IDX_D, IDX_H * IDX_D, N_EMBD, T, fq ? c.xq2 : c.xq, fq ? c.xd2 : c.xd, fq);
        gemv32(s, L.iproj, N_EMBD, c.cur, N_EMBD, c.iw, IDX_H, IDX_H, N_EMBD, T);
        idx_scores_run(s, c.iq, c.iw, IDX_H, 1.0f / sqrtf((float) (IDX_H * IDX_D)), L.ic, c.isc, o_.ctx, km, n_last, T, km.rslot == nullptr);
        idx_topk_run(c, s, c.isc, o_.ctx, c.isel, km.pos0, km.rpos, n_last, T);
        sel = c.isel;
    }
    const int nch = sel ? IDX_TOPK / ATT_CH : (n_last + ATT_CH - 1) / ATT_CH;
    attn_part(MQA_H, dim3((unsigned) nch, (unsigned) T), s, c.proj, L.mproj_rows, L.kc, L.vc, sel, km, c.pm, c.pl, c.po, nch);
    k_attn_merge<<<dim3((unsigned) MQA_H, (unsigned) T), 256, 0, s>>>(c.pm, c.pl, c.po, c.att, nch, MQA_H, fq ? c.xq : nullptr, fq ? c.xd : nullptr);
    CK(cudaMemcpyAsync(m.res, m.x, sizeof(float) * T * N_EMBD, cudaMemcpyDeviceToDevice, s));
    gemv_i8<true>(s, L.mwo, c.att, qw, m.res, N_EMBD, N_EMBD, qw, T, c.xq, c.xd, fq);
    // MoE: shared expert on rms(res) * ffn_norm, routing and routed latent on rms(x) * pre_exp_norm
    k_rms_rows2<<<T, 256, 0, s>>>(m.res, N_EMBD, L.ffn_norm, c.xf, N_EMBD, N_EMBD, RMS_EPS, fq ? c.xq : nullptr, fq ? c.xd : nullptr);
    k_rms_rows2<<<T, 256, 0, s>>>(m.x, N_EMBD, L.pre_exp_norm, c.sc, N_EMBD, N_EMBD, RMS_EPS, fq ? c.xq2 : nullptr, fq ? c.xd2 : nullptr);
    if (L.router_h) gemv16(s, L.router_h, N_EMBD, c.sc, N_EMBD, c.rlog, N_EXPERT, N_EXPERT, N_EMBD, T);
    else            gemv32(s, L.router, N_EMBD, c.sc, N_EMBD, c.rlog, N_EXPERT, N_EXPERT, N_EMBD, T);
    k_route_fast<<<T, 32, 0, s>>>(c.rlog, L.probs_b, c.ids, c.wts);
    gemv_i8<false>(s, L.lat_down, c.sc, N_EMBD, c.latent, LATENT, LATENT, N_EMBD, T, fq ? c.xq2 : c.xq, fq ? c.xd2 : c.xd, fq);
    if (m.lay.mx4c_down && m.lay.up == EF_MXFP4) {
        if (exp_ldcs) k_exp_up_mx4c<true><<<FF_EXP / 32, 256, 0, s>>>(m.pool, L.slot, c.ids, c.wts, T, c.latent, c.exp_mx4c, m.lat, LATENT, 0);
        else          k_exp_up_mx4c<false><<<FF_EXP / 32, 256, 0, s>>>(m.pool, L.slot, c.ids, c.wts, T, c.latent, c.exp_mx4c, m.lat, LATENT, 0);
        k_exp_down_mx4c<<<dim3(3, 28), 256, 0, s>>>(m.pool, (size_t) m.lay.dn_off(), c.exp_mx4c, m.lat, LATENT);
    } else {
        NC_FMT(m.lay.up, (exp_up<F>(s, exp_ldcs, exp_dedup, m.pool, L.slot, c.ids, T, c.latent, c.hq, c.hd)));
        NC_FMT(m.lay.down, (exp_down<F>(s, exp_ldcs, exp_dedup, m.pool, (size_t) m.lay.dn_off(), L.slot, c.ids, c.wts, T, c.hq, c.hd, m.lat, LATENT)));
    }
    k_rms_rows_strided<<<T, 256, 0, s>>>(m.lat, LATENT, L.routed_norm, c.lnorm, LATENT, RMS_EPS, fq ? c.xq2 : nullptr, fq ? c.xd2 : nullptr);
    CK(cudaMemcpyAsync(m.out, m.res, sizeof(float) * T * N_EMBD, cudaMemcpyDeviceToDevice, s));
    gemv_i8<false, true>(s, L.sh_up, c.xf, N_EMBD, c.ffh, L.sh_rows, L.sh_rows, N_EMBD, T, c.xq, c.xd, fq);
    gemv_i8<true>(s, L.sh_down, c.ffh, L.sh_rows, m.out, N_EMBD, N_EMBD, L.sh_rows, T, c.xq, c.xd);
    gemv_i8<true>(s, L.lat_up, c.lnorm, LATENT, m.out, N_EMBD, N_EMBD, LATENT, T, fq ? c.xq2 : c.xq, fq ? c.xd2 : c.xd, fq);
    k_rms_rows2<<<T, 256, 0, s>>>(m.out, N_EMBD, m.head_norm, m.hout, N_EMBD, N_EMBD, RMS_EPS);
}

void Engine::mtp_step(const int* toks, int T, int pos0, int hrow, int k, int* drafts) {
    if (!mtp_.on || T < 1 || T > MAXT || k > MAXT) throw std::runtime_error("mtp_step");
    const double t0 = now_s();
    Card& c = cards_[0];
    Mtp& m = mtp_;
    CK(cudaSetDevice(c.dev));
    sync_pt();
    CK(cudaMemcpyAsync(m.tok, vis_ids(toks, T), sizeof(int) * T, cudaMemcpyHostToDevice, c.st));
    mtp_forward(T, kvm(c, 0, pos0, nullptr, m.L), pos0 + T, m.hb + (size_t) hrow * N_EMBD, N_EMBD);
    int q = pos0 + T - 1;   // the MTP position of the row the next draft comes from: it predicts the token at q + 2
    static const bool fast_dpick = !std::getenv("NC_FAST_DRAFT_PICK") || std::atoi(std::getenv("NC_FAST_DRAFT_PICK")) != 0;
    for (int j = 0; j < k; ++j) {
        const float* h = m.hout + (size_t) (j == 0 ? T - 1 : 0) * N_EMBD;
        if (m.few_ok) gemv_mx4_i8(c.st, m.few_w, m.few_s, h, N_EMBD, m.dlog, o_.draft_vocab, o_.draft_vocab, N_EMBD, 1, c.xq, c.xd);
        else          gemv_i8<false>(c.st, c.outw, h, N_EMBD, m.dlog, o_.draft_vocab, o_.draft_vocab, N_EMBD, 1, c.xq, c.xd);
        if (fast_dpick) {
            RowSmpArr rsa{};
            rsa.r[0] = {sp_temp_, sp_min_p_ > 0.f ? (float) std::log(sp_min_p_) : -1e30f, (unsigned long long) sp_seed_, q + 2, 0};
            k_gsmp_p1<<<dim3(GSMP_G, 1), 256, 0, c.st>>>(m.dlog, o_.draft_vocab, o_.draft_vocab, 0, c.gs_bmax, c.gs_bidx);
            k_gsmp_p2_draft<<<dim3(GSMP_G, 1), 256, 0, c.st>>>(m.dlog, o_.draft_vocab, o_.draft_vocab, rsa, c.gs_bmax, c.gs_bidx, c.gs_gmax, c.gs_gidx, nullptr, 0);
            k_gsmp_fin_draft<<<1, 32, 0, c.st>>>(m.dlog, o_.draft_vocab, o_.draft_vocab, rsa, c.gs_bmax, c.gs_bidx, c.gs_gmax, c.gs_gidx, nullptr, nullptr, j, m.dtok, m.tok, m.bad, nullptr);
        } else {
            k_draft_pick<<<1, 1024, 0, c.st>>>(m.dlog, o_.draft_vocab, nullptr, sp_temp_, sp_min_p_, (unsigned long long) sp_seed_, q + 2,
                                               m.dtok + j, m.tok, m.bad + j);
        }
        if (j + 1 < k) {
            // the chained step: (this draft's MTP hidden, the draft) at q + 1.  hout row 0 is rewritten after it is read
            if (j == 0 && T > 1) CK(cudaMemcpyAsync(m.out, m.hout + (size_t) (T - 1) * N_EMBD, sizeof(float) * N_EMBD, cudaMemcpyDeviceToDevice, c.st));
            mtp_forward(1, kvm(c, 0, q + 1, nullptr, m.L), q + 2, (j == 0 && T > 1) ? m.out : m.hout, N_EMBD);
            ++q;
        }
    }
    int bad[MAXT] = {};
    if (k > 0) {
        CK(cudaMemcpyAsync(drafts, m.dtok, sizeof(int) * k, cudaMemcpyDeviceToHost, c.st));
        CK(cudaMemcpyAsync(bad, m.bad, sizeof(int) * k, cudaMemcpyDeviceToHost, c.st));
    }
    launched();
    CK(cudaStreamSynchronize(c.st));
    for (int j = 0; j < k; ++j)
        if (bad[j]) {
            ++n_bad_drafts_;
            std::fprintf(stderr, "WARN mtp: draft %d at position %d had no finite score (%ld so far); a fallback token was used, the target "
                         "still decides\n", j, pos0 + T + 1 + j, n_bad_drafts_);
        }
    t_mtp += now_s() - t0;
}

// --parallel: the MTP rows of several slots in one pass, then k drafts each (chained, the slots still drafting batched).
// r[i]: T rows (toks, MTP positions pos0..) whose trunk hidden rows are the slot's hbs rows 0..T-1.
void Engine::mtp_rows(MtpReq* r, int n, const MtpMore& more) {
    if (!mtp_.on || n < 1 || n > MAXT) throw std::runtime_error("mtp_rows");
    const double t0 = now_s();
    Card& c = cards_[0];
    Mtp& m = mtp_;
    CK(cudaSetDevice(c.dev));
    sync_pt();
    int tot = 0, maxn = 0;
    int* hm = h_meta_ + 5 * MAXT;   // step 0: rpos | rslot, then a 2 x MAXT block per chained step
    std::vector<int> toks;
    for (int i = 0; i < n; ++i) {
        if (r[i].T < 1 || tot + r[i].T > MAXT) throw std::runtime_error("mtp_rows T");
        if (r[i].hrow < 0 || r[i].hrow + r[i].T > MAXT) throw std::runtime_error("mtp_rows hrow");
        CK(cudaMemcpyAsync(m.hg + (size_t) tot * N_EMBD, m.hbs + ((size_t) r[i].slot * MAXT + r[i].hrow) * N_EMBD, sizeof(float) * (size_t) r[i].T * N_EMBD,
                           cudaMemcpyDeviceToDevice, c.st));
        for (int j = 0; j < r[i].T; ++j) {
            hm[tot + j] = r[i].pos0 + j; hm[MAXT + tot + j] = r[i].slot;
            toks.push_back(r[i].toks[j]);
            maxn = std::max(maxn, r[i].pos0 + j + 1);
        }
        tot += r[i].T;
    }
    CK(cudaMemcpyAsync(m.tok, vis_ids(toks.data(), tot), sizeof(int) * tot, cudaMemcpyHostToDevice, c.st));
    CK(cudaMemcpyAsync(m.rmeta, hm, sizeof(int) * 2 * MAXT, cudaMemcpyHostToDevice, c.st));
    mtp_forward(tot, kvm(c, 0, 0, m.rmeta, m.L), maxn, m.hg, N_EMBD);
    int kmax = 0;
    for (int i = 0; i < n; ++i) kmax = std::max(kmax, r[i].k);
    std::vector<int> act, q(n), last(n);
    {
        int off = 0;
        for (int i = 0; i < n; ++i) { q[(size_t) i] = r[i].pos0 + r[i].T - 1; last[(size_t) i] = off + r[i].T - 1; off += r[i].T; }
    }
    std::vector<int> act2;
    for (int j = 0; j < kmax; ++j) {
        act.clear();
        for (int i = 0; i < n; ++i) if (r[i].k > j) act.push_back(i);
        const int na = (int) act.size();
        // the head's input rows: step 0 the last MTP row of each slot, later the chained pass's output rows
        for (int a = 0; a < na; ++a)
            CK(cudaMemcpyAsync(m.hg2 + (size_t) a * N_EMBD, m.hout + (size_t) last[(size_t) act[(size_t) a]] * N_EMBD, sizeof(float) * N_EMBD,
                               cudaMemcpyDeviceToDevice, c.st));
        if (m.few_ok) gemv_mx4_i8(c.st, m.few_w, m.few_s, m.hg2, N_EMBD, m.dlog, o_.draft_vocab, o_.draft_vocab, N_EMBD, na, c.xq, c.xd);
        else          gemv_i8<false>(c.st, c.outw, m.hg2, N_EMBD, m.dlog, o_.draft_vocab, o_.draft_vocab, N_EMBD, na, c.xq, c.xd);
        act2.clear();
        static const bool fast_dpick = !std::getenv("NC_FAST_DRAFT_PICK") || std::atoi(std::getenv("NC_FAST_DRAFT_PICK")) != 0;
        if (fast_dpick) {
            RowSmpArr rsa{};
            for (int a = 0; a < na; ++a) {
                const int i = act[(size_t) a];
                rsa.r[a] = {r[i].temp, r[i].min_p > 0.f ? (float) std::log(r[i].min_p) : -1e30f, (unsigned long long) r[i].seed, q[(size_t) i] + 2, 0};
                m.h_dst_idx[a] = i;
            }
            CK(cudaMemcpyAsync(m.gs_dst_idx, m.h_dst_idx, sizeof(int) * na, cudaMemcpyHostToDevice, c.st));
            k_gsmp_p1<<<dim3(GSMP_G, (unsigned) na), 256, 0, c.st>>>(m.dlog, o_.draft_vocab, o_.draft_vocab, 0, c.gs_bmax, c.gs_bidx);
            k_gsmp_p2_draft<<<dim3(GSMP_G, (unsigned) na), 256, 0, c.st>>>(m.dlog, o_.draft_vocab, o_.draft_vocab, rsa, c.gs_bmax, c.gs_bidx, c.gs_gmax, c.gs_gidx, more ? m.gs_esum : nullptr, more ? 1 : 0);
            k_gsmp_fin_draft<<<(unsigned) na, 32, 0, c.st>>>(m.dlog, o_.draft_vocab, o_.draft_vocab, rsa, c.gs_bmax, c.gs_bidx, c.gs_gmax, c.gs_gidx, more ? m.gs_esum : nullptr, m.gs_dst_idx, j, m.dtok, m.tok + MAXT, m.bad, more ? m.p : nullptr);
        } else {
            for (int a = 0; a < na; ++a) {
                const int i = act[(size_t) a];
                k_draft_pick<<<1, 1024, 0, c.st>>>(m.dlog + (size_t) a * o_.draft_vocab, o_.draft_vocab, nullptr, r[i].temp, r[i].min_p,
                                                   (unsigned long long) r[i].seed, q[(size_t) i] + 2, m.dtok + (size_t) i * MAXT + j, m.tok + MAXT + a,
                                                   m.bad + (size_t) i * MAXT + j, more ? m.p + a : nullptr);
            }
        }
        if (more) {
            CK(cudaMemcpyAsync(m.h_p, m.p, sizeof(float) * na, cudaMemcpyDeviceToHost, c.st));
            launched();
            CK(cudaStreamSynchronize(c.st));
            for (int a = 0; a < na; ++a) { const int i = act[(size_t) a]; if (!more(i, j, m.h_p[a])) r[i].k = j + 1; }
        }
        for (int a = 0; a < na; ++a) if (r[act[(size_t) a]].k > j + 1) {   // the draft is the chained pass's token (rows in act2 order)
            CK(cudaMemcpyAsync(m.tok + act2.size(), m.tok + MAXT + a, sizeof(int), cudaMemcpyDeviceToDevice, c.st));
            act2.push_back(act[(size_t) a]);
        }
        if (act2.empty()) break;
        // the chained pass: (the draft, the head's input hidden) at q + 1 for every slot still drafting
        const int nb = (int) act2.size();
        int* hs = h_meta_ + 5 * MAXT + 2 * MAXT * (j + 1);
        int mx = 0, b = 0;
        for (int a = 0; a < na; ++a) {
            const int i = act[(size_t) a];
            if (r[i].k <= j + 1) continue;
            CK(cudaMemcpyAsync(m.hg + (size_t) b * N_EMBD, m.hg2 + (size_t) a * N_EMBD, sizeof(float) * N_EMBD, cudaMemcpyDeviceToDevice, c.st));
            hs[b] = q[(size_t) i] + 1; hs[MAXT + b] = r[i].slot;
            mx = std::max(mx, q[(size_t) i] + 2);
            last[(size_t) i] = b;
            ++q[(size_t) i];
            ++b;
        }
        CK(cudaMemcpyAsync(m.rmeta + 2 * MAXT * (j + 1), hs, sizeof(int) * 2 * MAXT, cudaMemcpyHostToDevice, c.st));
        mtp_forward(nb, kvm(c, 0, 0, m.rmeta + 2 * MAXT * (j + 1), m.L), mx, m.hg, N_EMBD);
    }
    std::vector<int> d((size_t) MAXT * MAXT), bad((size_t) MAXT * MAXT);
    if (kmax) CK(cudaMemcpyAsync(d.data(), m.dtok, sizeof(int) * MAXT * MAXT, cudaMemcpyDeviceToHost, c.st));
    if (kmax) CK(cudaMemcpyAsync(bad.data(), m.bad, sizeof(int) * MAXT * MAXT, cudaMemcpyDeviceToHost, c.st));
    launched();
    CK(cudaStreamSynchronize(c.st));
    for (int i = 0; i < n; ++i) for (int j = 0; j < r[i].k; ++j) r[i].drafts[j] = d[(size_t) i * MAXT + j];
    for (int i = 0; i < n; ++i) {
        int nb = 0, j0 = -1;
        for (int j = 0; j < r[i].k; ++j) if (bad[(size_t) i * MAXT + j]) { ++nb; if (j0 < 0) j0 = j; }
        if (!nb) continue;
        n_bad_drafts_ += nb;
        // was the MTP input (the slot's saved trunk hidden rows) already non-finite, or did the MTP pass make it so?
        std::vector<float> h((size_t) r[i].T * N_EMBD);
        CK(cudaMemcpy(h.data(), m.hbs + ((size_t) r[i].slot * MAXT + r[i].hrow) * N_EMBD, sizeof(float) * h.size(), cudaMemcpyDeviceToHost));
        size_t nf = 0;
        for (float v : h) nf += !std::isfinite(v);
        std::fprintf(stderr, "WARN mtp: slot %d, %d of %d drafts from position %d had no finite score (first: draft %d); input hidden rows "
                     "%d (row %d): %zu of %zu values non-finite; %ld so far; fallback tokens used, the target still decides\n",
                     r[i].slot, nb, r[i].k, r[i].pos0 + r[i].T + 1, j0, r[i].T, r[i].hrow, nf, h.size(), n_bad_drafts_);
    }
    t_mtp += now_s() - t0;
}

void Engine::save_profile(const std::string& path) {
    std::ofstream f(path);
    for (int il = 0; il < N_LAYER; ++il)
        for (int e = 0; e < N_EXPERT; ++e)
            if (hits_[(size_t) il][(size_t) e]) f << il << ' ' << e << ' ' << hits_[(size_t) il][(size_t) e] << '\n';
}

}  // namespace nc

namespace nc {
static std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> v; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(std::stoi(x));
    return v;
}
#include "nc_prefill_impl.inc"
#include "nc_adapt_impl.inc"
#include "nc_bank_impl.inc"
}  // namespace nc

// ----------------------------------------------------------------------------------------------------------------- serve
// The line protocol: ids in, ids out; the tokenizer, the chat template
// and tool-call parsing stay in Python.
//   stdout at start:  INFO engine=tridem-engine arch=nemochonk ... then  READY <max_context> stop
//   stdin:            GEN <max_new> [temperature=F top_p=F top_k=N min_p=F seed=N] id,id,...      STOP      QUIT
//   stdout:           [RESUME n]  PP <done> <total> <ms> <tok/s>  T <id> ...
//                     DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> <acc> <offered> <reused> 0 0
#include <condition_variable>
#include <set>
#include <deque>
#include <iostream>
#include <mutex>

namespace nc {

struct Sampler {
    // the target sample at a position is the Gumbel-max over the filtered candidates with the coupled noise g(seed, pos, id):
    // an exact sample of the filtered softmax, and the draft picker uses the same noise
    float temp = 1.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 0;
    std::vector<std::pair<float, int>> cand;
    int sample(const float* l, int pos) {
        // The full vocabulary remains eligible. Reduce the exact maximum and
        // visit surviving lanes in ascending id order with the same Gumbel draw.
#if defined(__AVX512F__)
        __m512 mxv=_mm512_set1_ps(-INFINITY);
        for (int i=0;i<N_VOCAB;i+=16) mxv=_mm512_max_ps(mxv,_mm512_loadu_ps(l+i));
        const __m512 mv=_mm512_set1_ps(_mm512_reduce_max_ps(mxv));
        int mx=0;
        for (int i=0;i<N_VOCAB;i+=16) {
            unsigned hits=_mm512_cmp_ps_mask(_mm512_loadu_ps(l+i),mv,_CMP_EQ_OQ);
            if (hits) { mx=i+__builtin_ctz(hits); break; }
        }
#elif defined(__AVX2__)
        __m256 mxv=_mm256_set1_ps(-INFINITY);
        for (int i=0;i<N_VOCAB;i+=8) mxv=_mm256_max_ps(mxv,_mm256_loadu_ps(l+i));
        __m128 m4=_mm_max_ps(_mm256_castps256_ps128(mxv),_mm256_extractf128_ps(mxv,1));
        m4=_mm_max_ps(m4,_mm_movehl_ps(m4,m4)); m4=_mm_max_ss(m4,_mm_movehdup_ps(m4));
        const __m256 mv=_mm256_set1_ps(_mm_cvtss_f32(m4));
        int mx=0;
        for (int i=0;i<N_VOCAB;i+=8) {
            const unsigned hits=(unsigned) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(l+i),mv,_CMP_EQ_OQ));
            if (hits) { mx=i+__builtin_ctz(hits); break; }
        }
#else
        const int mx = (int) (std::max_element(l, l + N_VOCAB) - l);
#endif
        if (temp <= 0.f) return mx;
        const float inv = 1.0f / temp, lmax = l[mx] * inv;
        const float floor_ = min_p > 0.f ? lmax + std::log(min_p) : -INFINITY;
        constexpr float GMAX = 17.5f;   // above any gumbel_noise value (u >= 2^-25)
        if (top_k <= 0 && top_p >= 1.f) {
            float best = lmax + gumbel_noise(seed, pos, mx); int bi = mx;
#if defined(__AVX512F__)
            for (int j=0;j<N_VOCAB;j+=16) {
                __m512 values=_mm512_mul_ps(_mm512_loadu_ps(l+j),_mm512_set1_ps(inv));
                unsigned mask=_mm512_cmp_ps_mask(values,_mm512_set1_ps(floor_),_CMP_GE_OQ);
                if (min_p<=0.f) mask &= _mm512_cmp_ps_mask(_mm512_add_ps(values,_mm512_set1_ps(GMAX)),_mm512_set1_ps(best),_CMP_GE_OQ);
                while (mask) {
                    const int i=j+__builtin_ctz(mask);
                    mask &= mask-1;
                    const float v=l[i]*inv;
                    float g=v+gumbel_noise(seed,pos,i);
                    if (g>best || (g==best && i<bi)) { best=g; bi=i; }
                }
            }
#elif defined(__AVX2__)
            for (int j=0;j<N_VOCAB;j+=8) {
                const __m256 values=_mm256_mul_ps(_mm256_loadu_ps(l+j),_mm256_set1_ps(inv));
                unsigned mask=(unsigned) _mm256_movemask_ps(_mm256_cmp_ps(values,_mm256_set1_ps(floor_),_CMP_GE_OQ));
                if (min_p<=0.f) mask &= (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_add_ps(values,_mm256_set1_ps(GMAX)),_mm256_set1_ps(best),_CMP_GE_OQ));
                while (mask) {
                    const int i=j+__builtin_ctz(mask);
                    mask &= mask-1;
                    const float v=l[i]*inv;
                    float g=v+gumbel_noise(seed,pos,i);
                    if (g>best || (g==best && i<bi)) { best=g; bi=i; }
                }
            }
#else
            for (int i = 0; i < N_VOCAB; ++i) {
                const float v = l[i] * inv;
                if (v < floor_ || v + GMAX < best) continue;
                const float g = v + gumbel_noise(seed, pos, i);
                if (g > best || (g == best && i < bi)) { best = g; bi = i; }
            }
#endif
            return bi;
        }
        const float fl = std::max(floor_, lmax - 30.f);   // the rest holds < 1e-8 of the mass
        cand.clear();
        for (int i = 0; i < N_VOCAB; ++i) { const float v = l[i] * inv; if (v >= fl) cand.push_back({v, i}); }
        std::sort(cand.begin(), cand.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        if (top_k > 0 && (int) cand.size() > top_k) cand.resize((size_t) top_k);
        size_t keep = cand.size();
        if (top_p < 1.f) {
            double tot = 0; for (auto& c : cand) tot += std::exp((double) c.first - lmax);
            double cum = 0;
            for (size_t i = 0; i < cand.size(); ++i) { cum += std::exp((double) cand[i].first - lmax) / tot; if (cum >= top_p) { keep = i + 1; break; } }
        }
        float best = -INFINITY; int bi = cand[0].second;
        for (size_t i = 0; i < keep; ++i) {
            const float g = cand[i].first + gumbel_noise(seed, pos, cand[i].second);
            if (g > best || (g == best && cand[i].second < bi)) { best = g; bi = cand[i].second; }
        }
        return bi;
    }
};

struct SpecStats { long rounds = 0, drafted = 0, accepted = 0; int open = 1; };   // open: resident positions without an MTP K/V row yet

// decode with MTP drafting.  On entry the trunk holds positions [0, n), x is the token at position n (sampled and already
// emitted, not yet in the trunk), the MTP KV holds its rows below n - 1 and hb row hrow is the trunk hidden of n - 1.
// Every token the trunk keeps is appended to resident.  emit(t) returns false to stop after t.
template <class Emit>
static void spec_decode(Engine& e, Sampler& smp, int k, int ctx, int x, int n, int hrow, int budget, std::vector<int>& resident,
                        SpecStats& st, Emit emit) {
    int pend[MAXT]; int pend_T = 1, pend_pos0 = n - 1, pend_hrow = hrow;
    pend[0] = x;
    while (budget > 0) {
        int kk = std::min(k, budget - 1);
        kk = std::min(kk, ctx - n - 1);
        if (kk < 0) break;
        int d[MAXT], rows[MAXT], out[MAXT];
        e.mtp_step(pend, pend_T, pend_pos0, pend_hrow, kk, d);
        rows[0] = x;
        for (int j = 0; j < kk; ++j) rows[j + 1] = d[j];
        e.forward(rows, kk + 1, n);
        int m = 0;
        for (int j = 0; j <= kk; ++j) {
            out[m++] = smp.sample(e.logits(j), n + j + 1);
            if (j < kk && out[m - 1] == d[j]) continue;
            break;
        }
        ++st.rounds; st.drafted += kk; st.accepted += m - 1;
        int em = 0; bool stop = false;
        for (int j = 0; j < m; ++j) { ++em; if (!emit(out[j])) { stop = true; break; } }
        e.keep(em);
        st.open = em;
        resident.push_back(x);
        for (int j = 0; j + 1 < em; ++j) resident.push_back(out[j]);
        budget -= em;
        if (stop) break;
        for (int j = 0; j < em; ++j) pend[j] = out[j];
        pend_T = em; pend_pos0 = n; pend_hrow = 0;
        x = out[em - 1]; n += em;
    }
}

class LineIn {   // stdin on its own thread, so STOP reaches a running request
public:
    LineIn() : th_([this] { std::string l; while (std::getline(std::cin, l)) push(l); push("QUIT"); }) { th_.detach(); }
    std::string next() { std::unique_lock<std::mutex> lk(m_); cv_.wait(lk, [&] { return !q_.empty(); }); auto l = q_.front(); q_.pop_front(); return l; }
    bool try_next(std::string& l, int wait_ms) {
        std::unique_lock<std::mutex> lk(m_);
        if (q_.empty() && wait_ms > 0) cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] { return !q_.empty(); });
        if (q_.empty()) return false;
        l = q_.front(); q_.pop_front(); return true;
    }
    bool stop_pending() {   // a STOP / PAUSE (or QUIT) waiting in the queue; STOP and PAUSE are consumed, QUIT stays
        std::lock_guard<std::mutex> lk(m_);
        for (auto it = q_.begin(); it != q_.end(); ++it) {
            if (*it == "STOP" || it->compare(0, 5, "PAUSE") == 0) { q_.erase(it); return true; }
            if (*it == "QUIT") return true;
        }
        return false;
    }
private:
    void push(const std::string& l) { { std::lock_guard<std::mutex> lk(m_); q_.push_back(l); } cv_.notify_one(); }
    std::mutex m_; std::condition_variable cv_; std::deque<std::string> q_; std::thread th_;
};

static int serve(Engine& e, const Opts& o) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::printf("INFO engine=tridem-engine arch=nemochonk backend=cuda cards=%zu layers=%d vocab=%d chunk=%d session_reuse=1 spec=%s images=0%s\n",
                o.cards.size(), N_LAYER, N_VOCAB, MAXT, e.has_mtp() && o.spec > 0 ? "mtp" : "off", e.placement().c_str());
    std::printf("READY %d stop\n", o.ctx);
    LineIn in;
    std::vector<int> resident;   // tokens whose state the engine holds (positions 0..size-1)
    int mtp_open = 1;            // how many of the last ones have no MTP K/V row yet
    Sampler smp;
    for (;;) {
        std::string line = in.next();
        if (line == "QUIT") return 0;
        if (line == "STOP" || line.empty() || line == "WRAP" || line.compare(0, 5, "PAUSE") == 0) continue;
        if (line.compare(0, 4, "GEN ") != 0) { std::printf("ERR unknown command\n"); continue; }
        std::istringstream ss(line.substr(4));
        int max_new = 0; ss >> max_new;
        std::string tok, ids_s;
        smp = Sampler();
        bool bad = false, seeded = false;
        std::vector<int> stops{2}, ids;
        try {
        while (ss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { ids_s = tok; break; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature") smp.temp = std::stof(v);
            else if (k == "top_p") smp.top_p = std::stof(v);
            else if (k == "top_k") smp.top_k = std::stoi(v);
            else if (k == "min_p") smp.min_p = std::stof(v);
            else if (k == "seed") { smp.seed = std::stoull(v); seeded = true; }
            else if (k == "stop_ids") { for (int x : parse_ints(v)) if (x >= 0 && x < N_VOCAB) stops.push_back(x); }
            else { static std::set<std::string> told; if (told.insert(k).second) std::fprintf(stderr, "NOTE GEN key %s ignored\n", k.c_str()); }
        }
        ids = parse_ints(ids_s);
        } catch (const std::exception&) { bad = true; }
        if (bad) { std::printf("ERR a value in the request could not be read\n"); continue; }
        auto is_stop = [&](int t) { return std::find(stops.begin(), stops.end(), t) != stops.end(); };
        if (!seeded) smp.seed = std::random_device{}() * 0x100000001ull ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        e.set_sampling(smp.temp, smp.min_p, smp.seed);
        const bool spec = e.has_mtp() && o.spec > 0;
        if (ids.empty() || (int) ids.size() >= o.ctx) { std::printf("ERR prompt length %zu\n", ids.size()); continue; }
        // prefix reuse: continue when the resident tokens are a proper prefix of the prompt
        size_t reuse = 0;
        if (!resident.empty() && resident.size() < ids.size() && std::equal(resident.begin(), resident.end(), ids.begin())) reuse = resident.size();
        if (reuse == 0) { e.reset(); resident.clear(); }
        else std::printf("RESUME %zu\n", reuse);
        try {
            const double t0 = now_s();
            const long f0 = e.n_fwd, fr0 = e.n_fwd_rows, ce0 = e.cpu_experts();
            const double tf0 = e.t_forward, tm0 = e.t_mtp;
            int pos = (int) reuse;
            const int total = (int) ids.size();
            double last_pp = t0;
            if (spec && reuse > 0 && e.hb_last() >= 0)   // the MTP rows the last request left open
                e.mtp_step(ids.data() + reuse - mtp_open + 1, mtp_open, (int) reuse - mtp_open, e.hb_last() - mtp_open + 1, 0, nullptr);
            int last_row = 0;
            while (pos < total) {
                if (o.pf_T > 0 && total - pos >= std::max(1, o.pf_min)) {   // batched prompt chunk
                    const int T = std::min(o.pf_T, total - pos);
                    e.prefill(ids.data() + pos, T, pos);
                    if (spec) { const int Tm = std::min(T, total - 1 - pos); if (Tm > 0) e.mtp_prefill(ids.data() + pos + 1, Tm, pos); }
                    pos += T; last_row = 0;
                    if (pos == total) e.pf_end();
                } else {
                const int T = std::min(MAXT, total - pos);
                e.forward(ids.data() + pos, T, pos);
                if (spec) { const int Tm = std::min(T, total - 1 - pos); if (Tm > 0) e.mtp_step(ids.data() + pos + 1, Tm, pos, 0, 0, nullptr); }
                pos += T; last_row = T - 1;
                }
                const double t = now_s();
                if (t - last_pp > 0.5 || pos == total) {
                    std::printf("PP %d %d %.0f %.1f\n", pos - (int) reuse, total - (int) reuse, (t - t0) * 1000, (pos - reuse) / (t - t0));
                    last_pp = t;
                }
            }
            resident.assign(ids.begin(), ids.end());
            const double t1 = now_s();
            int made = 0;
            std::string why = "length";
            // the last prompt chunk's last row holds the logits for the next token
            const float* lg = e.logits(last_row);
            SpecStats st;
            if (spec) {
                const int x = smp.sample(lg, total);
                std::printf("T %d\n", x);
                ++made;
                bool go = true;
                if (is_stop(x)) { why = "stop"; go = false; }
                else if (made >= max_new) go = false;
                else if (in.stop_pending()) { why = "cancel"; go = false; }
                if (go)
                    spec_decode(e, smp, o.spec, o.ctx, x, total, e.hb_last(), max_new - made, resident, st, [&](int t) {
                        std::printf("T %d\n", t);
                        ++made;
                        if (is_stop(t)) { why = "stop"; return false; }
                        if (made >= max_new) return false;
                        if (in.stop_pending()) { why = "cancel"; return false; }
                        return true;
                    });
            } else {
                while (made < max_new) {
                    const int t = smp.sample(lg, (int) resident.size());
                    std::printf("T %d\n", t);
                    ++made;
                    if (is_stop(t)) { why = "stop"; break; }
                    if (in.stop_pending()) { why = "cancel"; break; }
                    if ((int) resident.size() + 1 >= o.ctx) { why = "length"; break; }
                    if (made >= max_new) break;
                    e.forward(&t, 1, (int) resident.size());
                    resident.push_back(t);
                    lg = e.logits(0);
                }
            }
            mtp_open = st.open;
            const double t2 = now_s();
            std::fprintf(stderr, "INFO req: prompt %d (reused %zu) %.0f ms; decode %d in %.0f ms (%.1f tok/s); rounds %ld drafted %ld accepted %ld "
                         "(%.2f tok/round); forwards %ld (%.2f rows, %.2f ms avg); cpu experts/fwd %.1f; mtp %.0f ms; ctx end %zu\n",
                         total, reuse, (t1 - t0) * 1000, made, (t2 - t1) * 1000, made / std::max(1e-9, t2 - t1), st.rounds, st.drafted, st.accepted,
                         st.rounds ? (double) made / st.rounds : 0.0, e.n_fwd - f0, e.n_fwd > f0 ? (double) (e.n_fwd_rows - fr0) / (e.n_fwd - f0) : 0.0,
                         e.n_fwd > f0 ? (e.t_forward - tf0) / (e.n_fwd - f0) * 1000 : 0.0,
                         e.n_fwd > f0 ? (double) (e.cpu_experts() - ce0) / (e.n_fwd - f0) : 0.0, (e.t_mtp - tm0) * 1000, resident.size());
            std::printf("DONE %d %d %.0f %.0f %s %ld %ld %zu 0 0\n", made, total, (t1 - t0) * 1000, (t2 - t1) * 1000, why.c_str(), st.accepted,
                        st.drafted, reuse);
        } catch (const std::exception& ex) {
            std::printf("ERR forward: %s\n", ex.what());
            return 1;
        }
    }
}


// --------------------------------------------------------------------------------------------------- serve, --parallel
// Several conversations at once (READY ... multi=<n>): GEN ... rid=<id> ids; lines T / PP / DONE / ERR <rid> ...;
// STOP <rid>, PAUSE <rid> [keep] end one.  Each slot keeps its conversation (K/V pages, recurrent state) after it ends,
// for the next request that continues it; the K/V pages come from one pool of --ctx positions, idle slots give theirs
// up when an active one needs more.  The decode rounds run every decoding slot's rows in one forward (MTP drafts too).
struct SlotRun {
    enum State { FREE, IDLE, PREFILL, DECODE } st = FREE;
    long rid = -1;
    std::vector<int> resident, pages, ids, stops, pend;
    int pf_pos = 0; size_t reuse = 0;
    Sampler smp;
    int max_new = 0, made = 0, x = 0, pend_pos0 = 0, hrow = 0;
    // after a request: how many of the last resident positions have no MTP K/V row yet (a round ends with one for each
    // token it emitted); their trunk hidden rows end at saved row hrow.  The next request writes them all, or the draft
    // head would read whatever the page held before.
    int npend = 1;
    std::string why = "length";
    bool cancel = false;
    double t0 = 0, t1 = 0, last_pp = 0, used = 0;
    long rounds = 0, drafted = 0, accepted = 0;
    nc::RepeatFinder rf;       // the conversation while it decodes, for guesses from its own text
    std::vector<int> ck;       // the prompt of the last request (its end state is the slot's checkpoint)
    int ck_hrow = 0; bool ck_ok = false;
    bool mtp_dirty = false, ck_mtp_dirty = false;
    std::vector<uint64_t> pics;   // pictures whose rows this prompt still reads (kept in the picture cache until read)
};

static int serve_multi(Engine& e, const Opts& o) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int S = e.slots();
    const bool spec = e.has_mtp() && o.spec > 0;
    // pictures (GENI): Mistral's [IMG] / [IMG_BREAK] / [IMG_END] ids; the server lays out each picture's span
    constexpr int IMG = 10, IMG_BREAK = 12, IMG_END = 13;
    std::string vinfo = " images=0";
    if (e.has_vis()) {
        const nc::VisionHP& h = e.vis().hp();
        const nc::PictureSize largest = e.vis().size(1 << 20, 1 << 20);
        vinfo = " images=1 vision=nemochonk vision_patch=" + std::to_string(h.patch) + " vision_merge=" + std::to_string(h.merge) +
                " vision_max_size=" + std::to_string(h.max_size) + " image_token=" + std::to_string(IMG) + " image_break=" +
                std::to_string(IMG_BREAK) + " image_end=" + std::to_string(IMG_END) + " vision_room=chunk vision_room_mib=" +
                std::to_string((int) (e.vis().need_bytes(largest.w, largest.h) >> 20));
    }
    std::printf("INFO engine=tridem-engine arch=nemochonk backend=cuda cards=%zu layers=%d vocab=%d chunk=%d session_reuse=1 spec=%s%s parallel=%d%s\n",
                o.cards.size(), N_LAYER, N_VOCAB, MAXT, spec ? "mtp" : "off", vinfo.c_str(), S, e.placement().c_str());
    // Picture rows by content: each picture (pixel digest) gets pseudo token ids base, base - 1, ... for its rows,
    // kept for the life of the server, so prompt reuse matches the same picture and never other pixels; its rows sit
    // in the engine's pinned arena while cached (least recently used pictures leave when it is full).
    struct Pic { int base = 0, n = 0, row0 = -1, pins = 0; double used = 0; };
    std::map<uint64_t, Pic> pics;
    std::map<int, uint64_t> pic_by_base;
    int next_base = -16;
    auto pic_of = [&](int id) -> Pic* {   // the picture a pseudo id belongs to
        auto it = pic_by_base.lower_bound(id);
        if (it == pic_by_base.end()) return nullptr;
        Pic& p = pics[it->second];
        return p.base - id < p.n ? &p : nullptr;
    };
    if (e.has_vis()) e.vis_lookup = [&](int id) -> int {
        const Pic* p = pic_of(id);
        return p && p->row0 >= 0 ? p->row0 + (p->base - id) : -1;
    };
    auto arena_place = [&](Pic& np) -> bool {   // rows for np, first fit; unpinned least recently used pictures make room
        const int cap = e.vis_arena_rows();
        if (np.n > cap) return false;
        for (;;) {
            std::vector<std::pair<int, int>> iv;
            for (auto& kv : pics) if (kv.second.row0 >= 0) iv.push_back({kv.second.row0, kv.second.row0 + kv.second.n});
            std::sort(iv.begin(), iv.end());
            int at = 0;
            for (auto& x : iv) { if (x.first >= at + np.n) break; at = std::max(at, x.second); }
            if (at + np.n <= cap) { np.row0 = at; return true; }
            Pic* v = nullptr;
            for (auto& kv : pics) if (kv.second.row0 >= 0 && kv.second.pins == 0 && (!v || kv.second.used < v->used)) v = &kv.second;
            if (!v) return false;
            v->row0 = -1;
        }
    };
    auto unpin = [&](SlotRun& r) { for (uint64_t d : r.pics) { auto it = pics.find(d); if (it != pics.end() && it->second.pins > 0) --it->second.pins; } r.pics.clear(); };
    LineIn in;
    std::vector<SlotRun> sl((size_t) S);
    std::set<int> live_pages;
    std::set<int> freep;
    auto release = [&](SlotRun& r, size_t keep) {
        while (r.pages.size()>keep) {
            int p=r.pages.back(); r.pages.pop_back();
            live_pages.erase(p); freep.insert(p);
        }
    };
    for (int i = e.page_count() - 1; i >= 0; --i) freep.insert(i);
    std::deque<std::string> waiting;   // GEN lines with no slot yet
    // prompt-end checkpoints (one per slot) and RAM parking: pinned host blobs of [K/V pages][state][checkpoint state]
    const size_t SB = (e.state_bytes() + 4095) & ~(size_t) 4095, PB = e.kv_page_bytes();
    auto al = [](size_t b) { return (b + 4095) & ~(size_t) 4095; };
    uint8_t* ckmem = nullptr;
    CK(cudaHostAlloc((void**) &ckmem, SB * (size_t) S, cudaHostAllocPortable | cudaHostAllocMapped));
    struct Parked { std::vector<int> toks, ck; int hrow = 0, npend = 1, ck_hrow = 0, kv_n = 0; size_t off = 0, bytes = 0; double used = 0; bool mtp_dirty = false, ck_mtp_dirty = false; };
    std::vector<Parked> parked;
    const size_t arena_bytes = (size_t) o.park_mib << 20;
    uint8_t* arena = nullptr;
    if (arena_bytes) CK(cudaHostAlloc((void**) &arena, arena_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    std::fprintf(stderr, "INFO conversations: %d slots, K/V pool %d tokens (%d pages, %.1f KiB a page), state %.1f MiB a slot, RAM parking %d MiB\n",
                 S, e.page_count() * KV_PAGE, e.page_count(), PB / 1024.0, SB / 1048576.0, o.park_mib);
    if (std::getenv("NC_BANK_CHECK")) e.bank_test(arena,arena_bytes);
    std::printf("READY %d stop multi=%d\n", o.ctx, S);
    int held = -1;   // the parked entry that is about to be restored: it is never dropped, and the index follows removals
    auto arena_alloc = [&](size_t b, size_t& off) -> bool {   // first fit; the least recently used parked ones make room
        if (b > arena_bytes) return false;
        for (;;) {
            std::vector<std::pair<size_t, size_t>> iv;
            for (auto& p : parked) iv.push_back({p.off, p.off + p.bytes});
            std::sort(iv.begin(), iv.end());
            size_t at = 0;
            for (auto& x : iv) { if (x.first >= at + b) break; at = std::max(at, x.second); }
            if (at + b <= arena_bytes) { off = at; return true; }
            int v = -1;
            for (int i = 0; i < (int) parked.size(); ++i) if (i != held && (v < 0 || parked[(size_t) i].used < parked[(size_t) v].used)) v = i;
            if (v < 0) return false;
            std::fprintf(stderr, "INFO park: dropped a %zu-token conversation (RAM full)\n", parked[(size_t) v].toks.size());
            parked.erase(parked.begin() + v);
            if (v < held) --held;
        }
    };
    // slot v's conversation leaves VRAM: keep it in RAM when it is worth it
    auto park = [&](int v) {
        SlotRun& q = sl[(size_t) v];
        if (!arena || q.resident.size() < (size_t) o.park_min) return;
        const int np = (int) ((q.resident.size() + KV_PAGE - 1) / KV_PAGE);
        if (np > (int) q.pages.size()) return;
        const bool ck = q.ck_ok && q.ck.size() >= (size_t) o.park_min && q.ck.size() < q.resident.size() &&
                        std::equal(q.ck.begin(), q.ck.end(), q.resident.begin());
        const size_t kvb = al((size_t) np * PB), bytes = kvb + SB + (ck ? SB : 0);
        size_t off = 0;
        if (!arena_alloc(bytes, off)) return;
        const double t = now_s();
        e.kv_save(q.pages.data(), np, arena + off);
        e.state_save(v, arena + off + kvb);
        Parked p; p.toks = q.resident; p.hrow = q.hrow; p.npend = q.npend; p.kv_n = np; p.off = off; p.bytes = bytes; p.used = q.used; p.mtp_dirty = q.mtp_dirty; p.ck_mtp_dirty = q.ck_mtp_dirty;
        if (ck) { std::memcpy(arena + off + kvb + SB, ckmem + (size_t) v * SB, SB); p.ck = q.ck; p.ck_hrow = q.ck_hrow; }
        parked.push_back(std::move(p));
        size_t tot = 0; for (auto& x : parked) tot += x.bytes;
        std::fprintf(stderr, "INFO park: slot %d, %zu tokens (%.0f MiB) in %.0f ms; %zu parked, %.0f of %d MiB\n", v, q.resident.size(),
                     bytes / 1048576.0, (now_s() - t) * 1000, parked.size(), tot / 1048576.0, o.park_mib);
    };
    static const bool mdbg = std::getenv("NC_MDBG") != nullptr;
    // NC_POISON=1 (tests): every K/V page starts as NaN, so a row that is read before it was written shows
    std::vector<uint8_t*> poison;
    if (std::getenv("NC_POISON")) {
        poison.push_back(nullptr);
        CK(cudaHostAlloc((void**) &poison[0], PB, cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(poison[0], 0xFF, PB);
        std::fprintf(stderr, "NOTE NC_POISON: new K/V pages start as NaN\n");
    }
    auto dbg = [&](const char* what, int s) {
        if (!mdbg) return;
        for (int g = 0; g < (int) o.cards.size(); ++g) {
            CK(cudaSetDevice(o.cards[(size_t) g]));
            const cudaError_t er = cudaDeviceSynchronize();
            if (er != cudaSuccess) { std::fprintf(stderr, "FAULT after %s slot %d card %d: %s\n", what, s, g, cudaGetErrorString(er)); std::fflush(stderr); std::_Exit(3); }
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) { std::fprintf(stderr, "LAUNCH ERROR after %s slot %d card %d: %s\n", what, s, g, cudaGetErrorString(le)); std::fflush(stderr); std::_Exit(3); }
        }
        std::fprintf(stderr, "DBG %s slot %d ok\n", what, s);
    };
    // pages for positions [0, n) of slot s, taking them from idle slots (least recently used first) when the pool is out
    auto ensure = [&](int s, int n) -> bool {
        const int need = (n + KV_PAGE - 1) / KV_PAGE;
        if (need > e.page_count()) return false;
        SlotRun& r = sl[(size_t) s];
        bool grew = false;
        const size_t had = r.pages.size();
        while ((int) r.pages.size() < need) {
            if (freep.empty()) {
                int v = -1;
                for (int i = 0; i < S; ++i)
                    if (i != s && sl[(size_t) i].st == SlotRun::IDLE && !sl[(size_t) i].pages.empty() && (v < 0 || sl[(size_t) i].used < sl[(size_t) v].used)) v = i;
                if (v < 0) break;
                SlotRun& q = sl[(size_t) v];
                park(v);
                release(q,0);
                q.pages.clear(); q.resident.clear(); q.st = SlotRun::FREE;
                if (freep.empty()) break;
            }
            int p=*freep.begin(); freep.erase(freep.begin());
            live_pages.insert(p); r.pages.push_back(p); grew=true;
        }
        if (grew) e.set_pages(s, r.pages);
        if (o.bank_hot) e.bank_resize(live_pages.empty() ? 0 : 1+*live_pages.rbegin());
        if (!poison.empty()) for (size_t i = had; i < r.pages.size(); ++i) e.kv_load(&r.pages[i], 1, poison[0]);
        return (int) r.pages.size() >= need;
    };
    auto finish = [&](int s) {
        SlotRun& r = sl[(size_t) s];
        const double t2 = now_s();
        std::fprintf(stderr, "INFO req %ld slot %d: prompt %zu (reused %zu) %.0f ms; decode %d in %.0f ms (%.1f tok/s); rounds %ld drafted %ld accepted %ld; ctx end %zu\n",
                     r.rid, s, r.ids.size(), r.reuse, (r.t1 - r.t0) * 1000, r.made, (t2 - r.t1) * 1000, r.made / std::max(1e-9, t2 - r.t1),
                     r.rounds, r.drafted, r.accepted, r.resident.size());
        std::printf("DONE %ld %d %zu %.0f %.0f %s %ld %ld %zu 0 0\n", r.rid, r.made, r.ids.size(), (r.t1 - r.t0) * 1000, (t2 - r.t1) * 1000,
                    r.why.c_str(), r.accepted, r.drafted, r.reuse);
        // the pending tokens' rows start at hrow; a later request needs the last one and their number
        r.npend = std::max(1, (int) r.pend.size()); r.hrow += r.npend - 1;
        r.st = SlotRun::IDLE; r.used = t2; r.rid = -1; r.cancel = false;
    };
    // a token: T line, then whether the request goes on
    auto emit = [&](SlotRun& r, int t) -> bool {
        std::printf("T %ld %d\n", r.rid, t);
        ++r.made;
        if (std::find(r.stops.begin(), r.stops.end(), t) != r.stops.end()) { r.why = "stop"; return false; }
        if (r.cancel) { r.why = "cancel"; return false; }
        if (r.made >= r.max_new) return false;
        if ((int) r.resident.size() + 2 >= o.ctx) { r.why = "length"; return false; }
        return true;
    };
    auto admit = [&](const std::string& line) -> bool {   // false: no slot free now
        const bool geni = line.compare(0, 5, "GENI ") == 0;
        std::istringstream ss(line.substr(geni ? 5 : 4));
        int max_new = 0; ss >> max_new;
        std::string tok, ids_s, pic_file;
        Sampler smp; bool seeded = false;
        const size_t rid_at = line.find(" rid=");
        long rid = rid_at == std::string::npos ? -1 : std::strtol(line.c_str() + rid_at + 5, nullptr, 10);
        std::vector<int> stops{2}, ids;
        try {   // a value that does not parse ends this request, not the engine
        while (ss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) {
                if (geni && pic_file.empty()) { pic_file = tok; continue; }   // GENI: the picture file, then the ids
                ids_s = tok; break;
            }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature") smp.temp = std::stof(v);
            else if (k == "top_p") smp.top_p = std::stof(v);
            else if (k == "top_k") smp.top_k = std::stoi(v);
            else if (k == "min_p") smp.min_p = std::stof(v);
            else if (k == "seed") { smp.seed = std::stoull(v); seeded = true; }
            else if (k == "rid") {}
            else if (k == "stop_ids") { for (int x : parse_ints(v)) if (x >= 0 && x < N_VOCAB) stops.push_back(x); }
            else { static std::set<std::string> told; if (told.insert(k).second) std::fprintf(stderr, "NOTE GEN key %s ignored\n", k.c_str()); }
        }
        ids = parse_ints(ids_s);
        } catch (const std::exception&) { std::printf("ERR %ld a value in the request could not be read\n", rid); return true; }
        if (!seeded) smp.seed = std::random_device{}() * 0x100000001ull ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        if (ids.empty() || (int) ids.size() + 2 >= o.ctx) { std::printf("ERR %ld prompt length %zu\n", rid, ids.size()); return true; }
        // pictures: check each span, then its [IMG] ids become the picture's pseudo ids
        struct Want { uint64_t dig; size_t start, len; nc::Picture pic; };
        std::vector<Want> want;
        if (geni) {
            if (!e.has_vis()) { std::printf("ERR %ld this engine has no vision tower (--mmproj)\n", rid); return true; }
            std::vector<nc::Picture> pv;
            try { pv = nc::read_pictures(pic_file); } catch (const std::exception& x) { std::printf("ERR %ld pictures: %s\n", rid, x.what()); return true; }
            const int f = e.vis().hp().factor();
            size_t prev_end = 0;
            for (nc::Picture& p : pv) {
                const nc::PictureSize as = e.vis().size(p.w, p.h);
                const int nx = as.w / f, ny = as.h / f;
                const size_t st = p.start, len = (size_t) ny * (size_t) (nx + 1);
                bool ok = st >= prev_end && st + len <= ids.size();
                for (int y = 0; ok && y < ny; ++y)
                    for (int x = 0; ok && x <= nx; ++x)
                        ok = ids[st + (size_t) y * (nx + 1) + x] == (x < nx ? IMG : y + 1 < ny ? IMG_BREAK : IMG_END);
                if (!ok) { std::printf("ERR %ld a picture's tokens do not match its %dx%d grid at %zu\n", rid, nx, ny, st); return true; }
                prev_end = st + len;
                const uint64_t dig = nc::picture_digest(p);
                auto it = pics.find(dig);
                if (it == pics.end()) {
                    Pic np; np.n = nx * ny; np.base = next_base;
                    if ((long) next_base - np.n < -(1L << 30)) { std::printf("ERR %ld picture ids used up (restart the server)\n", rid); return true; }
                    next_base -= np.n;
                    it = pics.emplace(dig, np).first;
                    pic_by_base[np.base] = dig;
                }
                int k = 0;
                for (int y = 0; y < ny; ++y)
                    for (int x = 0; x < nx; ++x) ids[st + (size_t) y * (nx + 1) + x] = it->second.base - k++;
                want.push_back({dig, st, len, std::move(p)});
            }
        }
        // what this continues (longest): an idle slot's conversation or its prompt-end checkpoint, or a parked one (whole
        // or its checkpoint).  The slot: that one, else a free one, else the least recently used idle one (parked first).
        int best = -1, how = -1, pj = -1; size_t reuse = 0;   // how: 0 resident, 1 slot checkpoint, 2 parked, 3 parked checkpoint
        auto pref = [&](const std::vector<int>& t) {
            return t.size() > reuse && t.size() < ids.size() && std::equal(t.begin(), t.end(), ids.begin());
        };
        for (int i = 0; i < S; ++i) {
            const SlotRun& r = sl[(size_t) i];
            if (r.st != SlotRun::IDLE) continue;
            if (pref(r.resident)) { best = i; how = 0; reuse = r.resident.size(); }
            if (r.ck_ok && pref(r.ck)) { best = i; how = 1; reuse = r.ck.size(); }
        }
        for (size_t j = 0; j < parked.size(); ++j) {
            if (pref(parked[j].toks)) { best = -1; pj = (int) j; how = 2; reuse = parked[j].toks.size(); }
            if (!parked[j].ck.empty() && pref(parked[j].ck)) { best = -1; pj = (int) j; how = 3; reuse = parked[j].ck.size(); }
        }
        if (best < 0) {
            for (int i = 0; i < S; ++i) if (sl[(size_t) i].st == SlotRun::FREE) { best = i; break; }
            if (best < 0)
                for (int i = 0; i < S; ++i)
                    if (sl[(size_t) i].st == SlotRun::IDLE && (best < 0 || sl[(size_t) i].used < sl[(size_t) best].used)) best = i;
            if (best < 0) return false;
            if (how >= 2) held = pj;
            if (sl[(size_t) best].st == SlotRun::IDLE) park(best);
        }
        struct Unhold { int& h; ~Unhold() { h = -1; } } unhold{held};
        if (how < 0) reuse = 0;
        std::vector<uint64_t> pinned;
        for (Want& w : want) {   // rows of the pictures in the part of the prompt still to read
            if (w.start + w.len <= reuse) continue;   // inside the reused part: read already
            Pic& pc = pics[w.dig];
            pc.used = now_s();
            if (pc.row0 < 0) {
                const nc::PictureSize as = e.vis().size(w.pic.w, w.pic.h);
                nc::VisOut vo;
                e.vis_encode(w.pic, as, vo);
                if ((int) (vo.embd.size() / N_EMBD) != pc.n) { std::printf("ERR %ld picture rows %zu, expected %d\n", rid, vo.embd.size() / N_EMBD, pc.n); for (uint64_t d : pinned) --pics[d].pins; return true; }
                if (!arena_place(pc)) { std::printf("ERR %ld the picture cache is full (--vision-cache-mib)\n", rid); for (uint64_t d : pinned) --pics[d].pins; return true; }
                std::memcpy(e.vis_arena() + (size_t) pc.row0 * N_EMBD, vo.embd.data(), sizeof(float) * vo.embd.size());
                std::fprintf(stderr, "INFO req %ld picture %dx%d -> %dx%d, %d rows: %.0f ms (weights %.0f ms)\n", rid, w.pic.w, w.pic.h, as.w, as.h,
                             pc.n, e.vis().last_ms, e.vis().last_upload_ms);
            }
            ++pc.pins; pinned.push_back(w.dig);
        }
        SlotRun& r = sl[(size_t) best];
        const double t_rs = now_s();
        if (o.bank_hot) {
            release(r,(reuse+KV_PAGE-1)/KV_PAGE);
            // Give unused long conversations to the parking arena instead of
            // keeping experts displaced by stale pages across unrelated chats.
            if (how<2 && arena) for (int i=0;i<S;++i) {
                auto& q=sl[i];
                if (i==best || q.st!=SlotRun::IDLE || q.pages.size()<=256) continue;
                park(i); release(q,0); q.ck_ok=false; q.resident.clear(); q.st=SlotRun::FREE;
            }
        }
        if (how == 1) {   // back to the slot's prompt-end state
            e.state_load(best, ckmem + (size_t) best * SB);
            r.resident = r.ck; r.hrow = r.ck_hrow; r.npend = 1; r.mtp_dirty = r.ck_mtp_dirty;
        }
        if (how < 0 || how >= 2) { e.slot_reset(best); r.resident.clear(); r.mtp_dirty = false; }
        dbg("admit.reset", best);
        unpin(r); r.pics = pinned;
        r.rid = rid; r.ids = std::move(ids); r.stops = stops; r.smp = smp; r.max_new = std::max(1, max_new); r.made = 0;
        r.why = "length"; r.cancel = false; r.reuse = reuse; r.pf_pos = (int) reuse; r.rounds = r.drafted = r.accepted = 0;
        r.t0 = r.last_pp = now_s(); r.st = SlotRun::PREFILL;
        if (!ensure(best, std::min(o.ctx,(int)r.ids.size()+o.spec+2))) {
            std::printf("ERR %ld the context pool is full (other conversations hold it)\n", rid);
            r.st = SlotRun::IDLE; r.resident.clear(); r.rid = -1; r.ck_ok = false; unpin(r);
            return true;
        }
        if (how >= 2) {   // a parked conversation comes back from RAM
            Parked& p = parked[(size_t) held];
            const size_t kvb = al((size_t) p.kv_n * PB);
            const int np = (int) ((reuse + KV_PAGE - 1) / KV_PAGE);
            e.kv_load(r.pages.data(), np, arena + p.off, p.kv_n);
            e.state_load(best, arena + p.off + kvb + (how == 3 ? SB : 0));
            r.resident = how == 2 ? p.toks : p.ck; r.hrow = how == 2 ? p.hrow : p.ck_hrow;
            r.npend = how == 2 ? p.npend : 1;
            r.mtp_dirty = how == 2 ? p.mtp_dirty : p.ck_mtp_dirty;
            parked.erase(parked.begin() + held);
            held = -1;
        }
        if (how >= 1)
            std::fprintf(stderr, "INFO req %ld slot %d: %s, %zu tokens back in %.0f ms\n", rid, best,
                         how == 1 ? "the slot's prompt-end checkpoint" : how == 2 ? "a parked conversation" : "a parked prompt-end checkpoint",
                         reuse, (now_s() - t_rs) * 1000);
        if (spec && reuse > 0 && !r.mtp_dirty) {   // the MTP rows the last request left open, now that the last one's next token is known
            const int np = r.npend;
            Engine::MtpReq q{best, r.hrow - np + 1, np, r.ids.data() + reuse - np + 1, (int) reuse - np, 0, r.smp.temp, r.smp.min_p, r.smp.seed, nullptr};
            e.mtp_rows(&q, 1);
            dbg("admit.mtp", best);
        }
        return true;
    };
    auto on_line = [&](const std::string& line) -> bool {   // false: QUIT
        if (line == "QUIT") return false;
        if (line.empty() || line == "WRAP") return true;
        if (line.compare(0, 4, "GEN ") == 0 || line.compare(0, 5, "GENI ") == 0) {
            if (!waiting.empty() || !admit(line)) waiting.push_back(line);
            return true;
        }
        if (line.compare(0, 5, "STOP ") == 0 || line.compare(0, 6, "PAUSE ") == 0) {
            std::istringstream ss(line.substr(line[0] == 'S' ? 5 : 6));
            long rid = -1; ss >> rid;
            for (auto& r : sl) if (r.rid == rid && (r.st == SlotRun::PREFILL || r.st == SlotRun::DECODE)) r.cancel = true;
            for (auto it = waiting.begin(); it != waiting.end(); ++it)
                if (it->find(" rid=" + std::to_string(rid) + " ") != std::string::npos) {
                    std::printf("DONE %ld 0 0 0 0 cancel 0 0 0 0 0\n", rid);
                    waiting.erase(it);
                    break;
                }
            return true;
        }
        if (line == "STOP" || line.compare(0, 5, "PAUSE") == 0) { for (auto& r : sl) if (r.st == SlotRun::PREFILL || r.st == SlotRun::DECODE) r.cancel = true; return true; }
        std::printf("ERR unknown command\n");
        return true;
    };
    // the first token after a prompt (its logits in row lrow of the last forward / prefill)
    auto start_decode = [&](int s, int lrow) {
        SlotRun& r = sl[(size_t) s];
        unpin(r);
        r.resident.assign(r.ids.begin(), r.ids.end());
        if (spec && o.repeat) r.rf.sync(r.ids.data(), (int) r.ids.size());
        r.ck_ok = false;
        if ((int) r.ids.size() >= o.park_min) { e.state_save(s, ckmem + (size_t) s * SB); r.ck = r.ids; r.ck_hrow = r.hrow; r.ck_mtp_dirty = r.mtp_dirty; r.ck_ok = true; }
        r.t1 = now_s();
        const double t = r.t1;
        std::printf("PP %ld %zu %zu %.0f %.1f\n", r.rid, r.ids.size() - r.reuse, r.ids.size() - r.reuse, (t - r.t0) * 1000,
                    (r.ids.size() - r.reuse) / std::max(1e-9, t - r.t0));
        r.x = r.smp.sample(e.logits(lrow), (int) r.ids.size());
        r.pend.assign(1, r.x); r.pend_pos0 = (int) r.ids.size() - 1;
        if (!emit(r, r.x)) { finish(s); return; }
        r.st = SlotRun::DECODE;
    };
    // one prompt step of slot s: a batched chunk, or the remainder through forward_rows
    auto prefill_step = [&](int s) {
        SlotRun& r = sl[(size_t) s];
        if (r.cancel) { unpin(r); r.why = "cancel"; r.t1 = now_s(); r.resident.assign(r.ids.begin(), r.ids.begin() + r.pf_pos); r.st = SlotRun::IDLE;
                        r.ck_ok=false; r.resident.clear(); e.slot_reset(s); finish(s); return; }
        const int total = (int) r.ids.size(), rem = total - r.pf_pos;
        if (o.pf_T > 0 && rem >= std::max(1, o.pf_min)) {
            const int T = std::min(o.pf_T, rem);
            e.prefill_slot(r.ids.data() + r.pf_pos, T, r.pf_pos, s);
            dbg("prefill_slot", s);
            if (spec && !r.mtp_dirty) { const int Tm = std::min(T, total - 1 - r.pf_pos); if (Tm > 0) e.mtp_prefill_slot(r.ids.data() + r.pf_pos + 1, Tm, r.pf_pos, s); }
            dbg("mtp_prefill_slot", s);
            r.pf_pos += T; r.hrow = 0;
            if (r.pf_pos == total) start_decode(s, 0);
        } else {
            const int T = std::min(MAXT, rem);
            int rpos[MAXT], rsl[MAXT], seg[MAXT];
            for (int t = 0; t < T; ++t) { rpos[t] = r.pf_pos + t; rsl[t] = s; seg[t] = t == 0 ? s : -1; }
            e.forward_rows(r.ids.data() + r.pf_pos, T, rpos, rsl, seg);
            dbg("pf.forward_rows", s);
            const int row = T - 1;
            e.commit(&row, &s, 1);
            dbg("pf.commit", s);
            e.hb_save(s, 0, T);
            if (spec && !r.mtp_dirty) {
                const int Tm = std::min(T, total - 1 - r.pf_pos);
                if (Tm > 0) {
                    Engine::MtpReq q{s, 0, Tm, r.ids.data() + r.pf_pos + 1, r.pf_pos, 0, r.smp.temp, r.smp.min_p, r.smp.seed, nullptr};
                    e.mtp_rows(&q, 1);
                    dbg("pf.mtp_rows", s);
                }
            }
            r.pf_pos += T; r.hrow = T - 1;
            if (r.pf_pos == total) start_decode(s, T - 1);
        }
        if (r.st == SlotRun::PREFILL) {
            const double t = now_s();
            if (t - r.last_pp > 0.5) {
                std::printf("PP %ld %d %zu %.0f %.1f\n", r.rid, r.pf_pos - (int) r.reuse, r.ids.size() - r.reuse, (t - r.t0) * 1000,
                            (r.pf_pos - r.reuse) / std::max(1e-9, t - r.t0));
                r.last_pp = t;
            }
        }
    };
    int rr = 0;   // round-robin start for decode groups
    double tm_mtp = 0, tm_fwd = 0, tm_smp = 0, tm_cmt = 0; long n_fwd = 0, n_rows = 0, n_tok = 0; double tm_last = now_s();
    nc::DraftPlan plan; plan.fixed_bar = o.draft_bar;
    long n_rep = 0, n_rep_ok = 0, miss0 = 0, fet0 = 0, swp0 = 0; double tad0 = 0;
    // one decode round over the decoding slots (groups of rows that fit a forward)
    auto decode_round = [&]() {
        std::vector<int> dec;
        for (int i = 0; i < S; ++i) {
            const int s = (rr + i) % S;
            SlotRun& r = sl[(size_t) s];
            if (r.st != SlotRun::DECODE) continue;
            if (r.cancel) { r.why = "cancel"; finish(s); continue; }
            dec.push_back(s);
        }
        rr = (rr + 1) % S;
        // the most drafts a slot may bring: alone it has the whole step, together they share its rows
        static const int par_no_mtp_at = std::getenv("NC_PAR_NO_MTP") ? std::atoi(std::getenv("NC_PAR_NO_MTP")) : 5;
        static const int par_fair_mtp = !std::getenv("NC_PAR_FAIR_MTP") || std::atoi(std::getenv("NC_PAR_FAIR_MTP")) != 0;
        static const int par_mtp_skip = !std::getenv("NC_PAR_MTP_SKIP") || std::atoi(std::getenv("NC_PAR_MTP_SKIP")) != 0;
        const bool par_no_mtp = (par_no_mtp_at > 0 && (int) dec.size() >= par_no_mtp_at);
        const bool skip_mtp_grp = (par_mtp_skip && par_no_mtp);
        const int share = par_no_mtp ? 0 : std::max(1, MAXT / std::max(1, (int) dec.size()) - 1);
        size_t g0 = 0;
        while (g0 < dec.size()) {
            const double r0 = now_s();
            // this group's slots and their draft counts
            std::vector<int> grp, kk, nrep, nlen;   // nrep: guesses from repeated text to check (0 = the head drafts), nlen: how much matched
            std::vector<std::array<int, MAXT>> rep;  // those guesses
            int rows = 0, mrows = 0;   // trunk rows, MTP rows (each slot's pending tokens)
            size_t i = g0;
            for (; i < dec.size(); ++i) {
                SlotRun& r = sl[(size_t) dec[i]];
                const int n = (int) r.resident.size();
                const bool slot_spec = spec && !r.mtp_dirty;
                const bool will_mtp = slot_spec && !skip_mtp_grp;
                if (rows + 1 > MAXT || (will_mtp && mrows + (int) r.pend.size() > MAXT)) break;
                if (will_mtp) mrows += (int) r.pend.size();
                std::array<int, MAXT> g{}; int gl = 0, gn = 0;
                if (spec && o.repeat && !par_no_mtp) {
                    for (int j = r.rf.size(); j < n; ++j) r.rf.add(r.resident[(size_t) j]);
                    r.rf.add(r.x);
                    gn = r.rf.guess(MAXT - 1, N_VOCAB, g.data(), gl);
                    for (int j = gn; j < MAXT; ++j) g[(size_t) j] = -1;
                }
                int slot_share = share;
                if (par_fair_mtp && dec.size() > 1 && !par_no_mtp) {
                    const int slots_fit = std::min((int) dec.size(), MAXT) - (int) grp.size();
                    slot_share = std::max(0, (MAXT - rows) / std::max(1, slots_fit) - 1);
                }
                int gk = (gn && slot_share > 0) ? plan.repeat_rows(gl, std::min(gn, slot_share)) : 0;
                int k = 0;
                if (gk) k = std::min(gk, r.max_new - r.made - 1);
                else if (slot_spec && !par_no_mtp) k = std::min(std::min(o.spec, slot_share), r.max_new - r.made - 1);
                k = std::max(0, std::min(k, o.ctx - n - 2));
                k = std::min(k, MAXT - rows - 1);
                while (k >= 0 && !ensure(dec[i], n + k + 2)) --k;
                if (k < 0) { r.why = "length"; finish(dec[i]); continue; }
                grp.push_back(dec[i]); kk.push_back(k); nrep.push_back(gk ? k : 0); nlen.push_back(gl); rep.push_back(g); rows += 1 + k;
            }
            g0 = i;
            if (grp.empty()) continue;
            const int ng = (int) grp.size();
            std::vector<int> d((size_t) ng * MAXT, 0);
            std::vector<double> chance((size_t) ng, 1.0);
            std::vector<int> made((size_t) ng, 0), keep((size_t) ng, 0);   // drafts the head made, drafts to check
            std::vector<std::array<float, MAXT>> ps((size_t) ng);
            if (spec) {
                if (skip_mtp_grp) {
                    for (int i = 0; i < ng; ++i) sl[(size_t) grp[(size_t) i]].mtp_dirty = true;
                } else {
                    std::vector<Engine::MtpReq> q;
                    std::vector<int> q_gi;
                    for (int i = 0; i < ng; ++i) {
                        SlotRun& r = sl[(size_t) grp[(size_t) i]];
                        if (r.mtp_dirty) continue;
                        q.push_back({grp[(size_t) i], r.hrow, (int) r.pend.size(), r.pend.data(), r.pend_pos0, nrep[(size_t) i] ? 0 : kk[(size_t) i], r.smp.temp, r.smp.min_p,
                                     r.smp.seed, d.data() + (size_t) i * MAXT});
                        q_gi.push_back(i);
                    }
                    if (!q.empty()) {
                        const double a0 = now_s();
                        e.mtp_rows(q.data(), (int) q.size(), [&](int qi, int j, float p) {
                            const int gi = q_gi[(size_t) qi];
                            const double a = chance[(size_t) gi] * plan.hold(j, p), bar = plan.bar();
                            ps[(size_t) gi][(size_t) j] = p; made[(size_t) gi] = j + 1;
                            if (a < bar) return false;
                            chance[(size_t) gi] = a; keep[(size_t) gi] = j + 1;
                            return a * plan.usual(j + 1) > bar;
                        });
                        tm_mtp += now_s() - a0;
                        dbg("dec.mtp_rows", -1);
                    }
                    for (int i = 0; i < ng; ++i) {
                        if (nrep[(size_t) i]) std::copy_n(rep[(size_t) i].begin(), nrep[(size_t) i], d.begin() + i * MAXT);
                        else if (!sl[(size_t) grp[(size_t) i]].mtp_dirty) kk[(size_t) i] = keep[(size_t) i];
                    }
                }
            }
            int tok[MAXT], rpos[MAXT], rsl[MAXT], seg[MAXT], off[MAXT];
            int T = 0;
            for (int i = 0; i < ng; ++i) {
                SlotRun& r = sl[(size_t) grp[(size_t) i]];
                const int n = (int) r.resident.size();
                off[i] = T;
                for (int j = 0; j <= kk[(size_t) i]; ++j) {
                    tok[T] = j == 0 ? r.x : d[(size_t) i * MAXT + j - 1];
                    rpos[T] = n + j; rsl[T] = grp[(size_t) i]; seg[T] = j == 0 ? grp[(size_t) i] : -1;
                    ++T;
                }
            }
            const double a1 = now_s();
            static const bool use_gsmp = !std::getenv("NC_GPU_SAMPLE") || std::atoi(std::getenv("NC_GPU_SAMPLE")) != 0;
            bool can_gsmp = use_gsmp;
            RowSmp rsmp[MAXT];
            int gtoks[MAXT] = {}, gbad[MAXT] = {};
            if (can_gsmp) {
                for (int i = 0; i < ng && can_gsmp; ++i) {
                    const SlotRun& r = sl[(size_t) grp[(size_t) i]];
                    if (r.smp.top_p < 1.f || r.smp.top_k > 0) { can_gsmp = false; break; }
                    const int n = (int) r.resident.size(), k = kk[(size_t) i];
                    const float lm = r.smp.min_p > 0.f ? (float) std::log(r.smp.min_p) : -1e30f;
                    for (int j = 0; j <= k; ++j)
                        rsmp[off[i] + j] = {r.smp.temp, lm, (unsigned long long) r.smp.seed, n + j + 1, 0};
                }
            }
            if (can_gsmp) e.forward_rows(tok, T, rpos, rsl, seg, rsmp, gtoks, gbad);
            else          e.forward_rows(tok, T, rpos, rsl, seg);
            tm_fwd += now_s() - a1; ++n_fwd; n_rows += T;
            const double a2 = now_s();
            dbg("dec.forward_rows", -1);
            int crow[MAXT], cslot[MAXT];
            std::vector<int> ems((size_t) ng);
            std::vector<std::vector<int>> outs((size_t) ng);
            for (int i = 0; i < ng; ++i) {
                SlotRun& r = sl[(size_t) grp[(size_t) i]];
                const int n = (int) r.resident.size(), k = kk[(size_t) i];
                std::vector<int>& out = outs[(size_t) i];
                for (int j = 0; j <= k; ++j) {
                    out.push_back(can_gsmp ? gtoks[off[i] + j] : r.smp.sample(e.logits(off[i] + j), n + j + 1));
                    if (j < k && out.back() == d[(size_t) i * MAXT + j]) continue;
                    break;
                }
                ++r.rounds; r.drafted += k; r.accepted += (long) out.size() - 1;
                if (nrep[(size_t) i]) { n_rep += k; n_rep_ok += (long) out.size() - 1; }
                // what held, also for guesses that were not used: the model's tokens are known up to its first other choice
                for (int j = 0; j < made[(size_t) i] && j < (int) out.size(); ++j) {
                    const bool ok = out[(size_t) j] == d[(size_t) i * MAXT + j];
                    plan.saw(j, ps[(size_t) i][(size_t) j], ok);
                    if (!ok) break;
                }
                if (nlen[(size_t) i]) for (int j = 0; j < MAXT - 1 && j < (int) out.size() && rep[(size_t) i][(size_t) j] >= 0; ++j) {
                    const bool ok = out[(size_t) j] == rep[(size_t) i][(size_t) j];
                    plan.saw_repeat(nlen[(size_t) i], ok);
                    if (!ok) break;
                }
                ems[(size_t) i] = (int) out.size();
                crow[i] = off[i] + (int) out.size() - 1; cslot[i] = grp[(size_t) i];
            }
            // tokens out, then keep rows (the emitted ones; a stop keeps the rows up to it)
            for (int i = 0; i < ng; ++i) {
                SlotRun& r = sl[(size_t) grp[(size_t) i]];
                const std::vector<int>& out = outs[(size_t) i];
                int em = 0; bool stop = false;
                for (size_t j = 0; j < out.size(); ++j) { ++em; if (!emit(r, out[j])) { stop = true; break; } }
                ems[(size_t) i] = em;
                crow[i] = off[i] + em - 1;
                const int n = (int) r.resident.size();
                r.resident.push_back(r.x);
                for (int j = 0; j + 1 < em; ++j) r.resident.push_back(out[(size_t) j]);
                r.pend.assign(out.begin(), out.begin() + em); r.pend_pos0 = n; r.hrow = 0;
                r.x = out[(size_t) em - 1];
                if (stop) r.st = SlotRun::IDLE;   // finished below, after the commit
            }
            tm_smp += now_s() - a2;
            for (int i = 0; i < ng; ++i) n_tok += ems[(size_t) i];
            const double a3 = now_s();
            e.commit(crow, cslot, ng);
            dbg("dec.commit", -1);
            for (int i = 0; i < ng; ++i) {
                SlotRun& r = sl[(size_t) grp[(size_t) i]];
                if (!r.mtp_dirty) {
                    e.hb_save(grp[(size_t) i], off[i], kk[(size_t) i] + 1);
                    dbg("dec.hb_save", grp[(size_t) i]);
                }
                if (r.st == SlotRun::IDLE) finish(grp[(size_t) i]);
            }
            tm_cmt += now_s() - a3;
            if (spec && !skip_mtp_grp) {
                int nt = 0; bool head = true;
                for (int i = 0; i < ng; ++i) { nt += ems[(size_t) i]; head &= (nrep[(size_t) i] == 0 && !sl[(size_t) grp[(size_t) i]].mtp_dirty); }
                plan.step(T, nt, (now_s() - r0) * 1000, head);
            }
        }
        const double tn = now_s();
        static const double stat_s = std::getenv("NC_STAT_S") ? std::atof(std::getenv("NC_STAT_S")) : 10.0;
        if (tn - tm_last > stat_s && n_fwd > 0) {
            std::fprintf(stderr, "STAT decode: %ld forwards (%.1f rows each), %.1f tokens each; ms per forward: mtp %.2f forward %.2f sample %.2f commit %.2f; draft bar %.2f, a row %.2f ms; from repeated text %ld of %ld held; experts not in VRAM %.1f a forward, %.1f fetched, %.1f swapped (%.2f ms)\n",
                         n_fwd, (double) n_rows / n_fwd, (double) n_tok / n_fwd, tm_mtp * 1000 / n_fwd, tm_fwd * 1000 / n_fwd, tm_smp * 1000 / n_fwd,
                         tm_cmt * 1000 / n_fwd, plan.bar(), plan.slope(), n_rep_ok, n_rep, (double) (e.missing() - miss0) / n_fwd, (double) (e.fetched() - fet0) / n_fwd, (double) (e.n_swaps - swp0) / n_fwd, (e.t_adapt - tad0) * 1000 / n_fwd);
            miss0 = e.missing(); fet0 = e.fetched(); swp0 = e.n_swaps; tad0 = e.t_adapt;
            n_rep = n_rep_ok = 0;
            tm_mtp = tm_fwd = tm_smp = tm_cmt = 0; n_fwd = n_rows = n_tok = 0; tm_last = tn;
        }
    };
    double mode_t = now_s(); bool in_pf = true;
    for (;;) {
        bool any_pf = false, any_dec = false;
        for (auto& r : sl) { any_pf |= r.st == SlotRun::PREFILL; any_dec |= r.st == SlotRun::DECODE; }
        std::string line;
        // input: wait when there is nothing to do, else take what is there
        while (in.try_next(line, any_pf || any_dec ? 0 : 50)) {
            if (!on_line(line)) return 0;
            any_pf = any_dec = false;
            for (auto& r : sl) { any_pf |= r.st == SlotRun::PREFILL; any_dec |= r.st == SlotRun::DECODE; }
        }
        while (!waiting.empty()) {   // a slot came free
            const std::string w = waiting.front();
            waiting.pop_front();
            if (!admit(w)) { waiting.push_front(w); break; }
        }
        any_pf = any_dec = false;
        for (auto& r : sl) { any_pf |= r.st == SlotRun::PREFILL; any_dec |= r.st == SlotRun::DECODE; }
        if (!any_pf && !any_dec) continue;
        // prompts and decode take turns: a prompt runs up to 2 s while others decode, decode then runs 0.6 s
        const double t = now_s();
        if (any_pf && (!any_dec || (in_pf ? t - mode_t < 2.0 : t - mode_t >= 0.6))) {
            if (!in_pf) { in_pf = true; mode_t = t; }
            int s = -1;
            for (int i = 0; i < S; ++i) if (sl[(size_t) i].st == SlotRun::PREFILL && (s < 0 || sl[(size_t) i].t0 < sl[(size_t) s].t0)) s = i;
            try { prefill_step(s); }
            catch (const std::exception& ex) { std::printf("ERR %ld forward: %s\n", sl[(size_t) s].rid, ex.what()); return 1; }
        } else {
            if (in_pf) { in_pf = false; mode_t = t; }
            try { decode_round(); }
            catch (const std::exception& ex) { std::printf("ERR forward: %s\n", ex.what()); return 1; }
        }
    }
}

}  // namespace nc

// --------------------------------------------------------------------------------------------------------------- main
using namespace nc;

int main(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); return argv[++i]; };
        if (a == "--model" || a == "-m") o.gguf = nx();
        else if (a == "--cards" || a == "--gpus") o.cards = parse_ints(nx());
        else if (a == "--ctx") o.ctx = std::stoi(nx());
        else if (a == "--cpu-threads") o.cpu_threads = std::stoi(nx());
        else if (a == "--cpu-list") o.cpu_list = parse_ints(nx());
        else if (a == "--reserve-mib") o.reserve_mib = std::stoi(nx());
        else if (a == "--profile") o.profile_in = nx();
        else if (a == "--profile-save") o.profile_out = nx();
        else if (a == "--ids") {   // a comma list, or @file holding one
            std::string v = nx();
            if (!v.empty() && v[0] == '@') { std::ifstream f(v.substr(1)); std::stringstream b; b << f.rdbuf(); v = b.str(); }
            o.ids = parse_ints(v);
        }
        else if (a == "--n") o.n_gen = std::stoi(nx());
        else if (a == "--dump") o.dump = nx();
        else if (a == "--dump-layers") o.dump_layers = nx();
        else if (a == "--serve") o.serve = true;
        else if (a == "--mqa-split") o.mqa_split = std::stoi(nx()) != 0;
        else if (a == "--kv") { const std::string v = nx(); if (v == "q8") o.kv_q8 = true; else if (v == "f16") o.kv_q8 = false; else throw std::runtime_error("--kv f16|q8"); }
        else if (a == "--dense") { const std::string v = nx(); if (v != "q8" && v != "bf16") throw std::runtime_error("--dense q8|bf16"); o.q8 = v == "q8"; }
        else if (a == "--dump-all") o.dump_all = nx();
        else if (a == "--mtp") o.mtp = nx();
        else if (a == "--spec") o.spec = std::stoi(nx());
        else if (a == "--draft-bar") o.draft_bar = std::stof(nx());
        else if (a == "--repeat") o.repeat = std::stoi(nx()) != 0;
        else if (a == "--draft-vocab") o.draft_vocab = std::stoi(nx());
        else if (a == "--temp") o.temp = std::stof(nx());
        else if (a == "--min-p") o.min_p = std::stof(nx());
        else if (a == "--seed") o.seed = std::stoull(nx());
        else if (a == "--pf-chunk") { const std::string v = nx(); o.pf_T = v == "auto" ? -1 : std::stoi(v); }
        else if (a == "--pf-stage") o.pf_scap = std::stoi(nx());
        else if (a == "--pf-min") o.pf_min = std::stoi(nx());
        else if (a == "--parallel") o.parallel = std::max(1, std::stoi(nx()));
        else if (a == "--bank-hot") o.bank_hot = std::stoi(nx());
        else if (a == "--park-mib") o.park_mib = std::max(0, std::stoi(nx()));
        else if (a == "--mmproj") o.mmproj = nx();
        else if (a == "--vision-card") o.vis_card = std::stoi(nx());
        else if (a == "--vision-cache-mib") o.vis_cache_mib = std::max(16, std::stoi(nx()));
        else if (a == "--park-min") o.park_min = std::max(1, std::stoi(nx()));
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (o.cards.empty()) {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { std::fprintf(stderr, "ERROR no NVIDIA card found\n"); return 2; }
        for (int i = 0; i < std::min(n, 4); ++i) o.cards.push_back(i);
    }
    if (o.pf_T < 0) { o.pf_auto = true; o.pf_T = o.cards.size() > 2 ? 12288 : o.cards.size() > 1 ? 10496 : 8192; }   // "auto"
    try {
        Engine e(o);
        e.load();
        o.pf_T = e.pf_T();   // "auto" may have made it smaller
        if (!o.mmproj.empty()) {
            if (o.serve && o.parallel > 1) e.vis_open(o.mmproj, o.vis_card, o.vis_cache_mib);
            else std::fprintf(stderr, "NOTE --mmproj is for --serve --parallel 2 or more: pictures are off\n");
        }
        if (o.serve) {   // _Exit: the stdin reader thread holds the stdin lock in read(), so exit()'s stdio flush would wait forever
            const int rc = o.parallel > 1 ? serve_multi(e, o) : serve(e, o);
            std::fflush(stdout); std::fflush(stderr);
            std::_Exit(rc);
        }
        if (!o.ids.empty()) {
            const bool spec = e.has_mtp() && o.spec > 0;
            Sampler smp; smp.temp = o.temp; smp.min_p = o.min_p; smp.seed = o.seed;
            e.set_sampling(smp.temp, smp.min_p, smp.seed);
            const double t0 = now_s();
            const int total = (int) o.ids.size();
            int pos = 0;
            std::ofstream fall;
            if (!o.dump_all.empty()) fall.open(o.dump_all, std::ios::binary);
            int lastT = 1;
            int i0 = 0;
            if (o.pf_T > 0) {   // batched prompt chunks, the remainder below pf_min through forward()
                while (total - i0 >= std::max(1, o.pf_min)) {
                    const int T = std::min(o.pf_T, total - i0);
                    e.prefill(o.ids.data() + i0, T, i0);
                    if (spec) { const int Tm = std::min(T, total - 1 - i0); if (Tm > 0) e.mtp_prefill(o.ids.data() + i0 + 1, Tm, i0); }
                    i0 += T; pos = i0; lastT = 1;
                }
                e.pf_end();
            }
            for (int i = i0; i < total; i += MAXT) {
                const int T = std::min(MAXT, total - i);
                e.forward(o.ids.data() + i, T, pos);
                if (spec) { const int Tm = std::min(T, total - 1 - i); if (Tm > 0) e.mtp_step(o.ids.data() + i + 1, Tm, i, 0, 0, nullptr); }
                pos += T; lastT = T;
                if (fall) fall.write((const char*) e.logits(0), sizeof(float) * (size_t) T * N_VOCAB);
            }
            const double t1 = now_s();
            const float* lg = e.logits(lastT - 1);
            std::fprintf(stderr, "INFO prompt %d tokens in %.3f s (%.1f tok/s), cpu %.3f s over %ld jobs\n", total, t1 - t0,
                         total / (t1 - t0), e.t_cpu, e.n_cpu_jobs);
            if (!o.dump.empty()) { std::ofstream f(o.dump, std::ios::binary); f.write((const char*) lg, sizeof(float) * N_VOCAB); }
            std::vector<int> idx(N_VOCAB);
            for (int k = 0; k < N_VOCAB; ++k) idx[(size_t) k] = k;
            std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
            for (int k = 0; k < 20; ++k) std::printf("%d\t%.4f\n", idx[(size_t) k], lg[idx[(size_t) k]]);
            if (std::getenv("NC_BENCH_T")) {
                // forward cost per row count at decode positions (each pass keeps one row)
                int p0 = total;
                if (const char* bp = std::getenv("NC_BENCH_POS")) {   // fill the context to this depth first (the prompt repeated)
                    const int want = std::atoi(bp);
                    const double tb = now_s();
                    while (p0 + MAXT < want) { e.forward(o.ids.data() + (p0 % (total - MAXT)), MAXT, p0); p0 += MAXT; }
                    std::fprintf(stderr, "BENCH filled to %d in %.1f s\n", p0, now_s() - tb);
                }
                for (int T = 1; T <= MAXT; ++T) {
                    e.prof_ms_.clear(); e.prof_n_.clear();
                    const double cpu0 = e.t_cpu, cu0 = e.cpu_t_up(), cd0 = e.cpu_t_down(), cb0 = e.cpu_t_bar(), cw0 = e.cpu_t_wait();
                    const long ne0 = e.cpu_experts(), nf0 = e.fetched();
                    const double tb = now_s();
                    for (int r = 0; r < 12; ++r) { e.forward(o.ids.data() + r * 3 % (total - MAXT), T, p0); e.keep(1); ++p0; }
                    const double dt = (now_s() - tb) / 12;
                    const double nex = (e.cpu_experts() - ne0) / 12.0;
                    std::fprintf(stderr, "BENCH T=%d  %.2f ms per forward, cpu %.2f ms (up %.2f bar %.2f dn %.2f wait %.2f), %.1f CPU experts (%.1f us each), %.1f fetched\n", T, dt * 1000,
                                 (e.t_cpu - cpu0) / 12 * 1000, (e.cpu_t_up() - cu0) / 12 * 1000, (e.cpu_t_bar() - cb0) / 12 * 1000,
                                 (e.cpu_t_down() - cd0) / 12 * 1000, (e.cpu_t_wait() - cw0) / 12 * 1000,
                                 nex, nex > 0 ? (e.t_cpu - cpu0) / 12 / nex * 1e6 : 0.0, (e.fetched() - nf0) / 12.0);
                    if (!e.prof_ms_.empty()) {
                        std::vector<std::pair<double, std::string>> v;
                        for (auto& kv : e.prof_ms_) v.push_back({kv.second / 12, kv.first});
                        std::sort(v.rbegin(), v.rend());
                        double tot = 0; long nk = 0;
                        for (auto& x : v) { tot += x.first; nk += e.prof_n_[x.second]; }
                        std::fprintf(stderr, "   kernels %.3f ms over %.0f launches on card 0\n", tot, nk / 12.0);
                        const size_t top = std::getenv("NC_PROF_ALL") ? v.size() : 8;
                        for (size_t i = 0; i < v.size() && i < top; ++i) std::fprintf(stderr, "   %7.3f ms  n=%5.0f  %s\n", v[i].first, e.prof_n_[v[i].second] / 12.0, v[i].second.c_str());
                    }
                }
                e.prof_ms_.clear();
            }
            if (o.n_gen > 0) {
                std::vector<int> out, resident(o.ids);
                const double tg0 = now_s();
                e.t_cpu = 0; e.t_enqueue = 0; e.t_forward = 0; e.t_mtp = 0;
                int tok = smp.sample(lg, total);
                out.push_back(tok);
                SpecStats st;
                if (spec) {
                    spec_decode(e, smp, o.spec, o.ctx, tok, total, e.hb_last(), o.n_gen - 1, resident, st, [&](int t) {
                        out.push_back(t); return (int) out.size() < o.n_gen; });
                } else {
                    while ((int) out.size() < o.n_gen) {
                        e.forward(&tok, 1, pos++);
                        tok = smp.sample(e.logits(0), pos);
                        out.push_back(tok);
                    }
                }
                const double dt = now_s() - tg0;
                std::printf("GEN");
                for (int t : out) std::printf(" %d", t);
                std::printf("\n");
                std::fprintf(stderr, "INFO decode %zu tokens in %.3f s (%.2f tok/s), cpu %.3f s, enqueue %.3f s of forward %.3f s, mtp %.3f s, adapt %.3f s (%ld swaps)\n",
                             out.size(), dt, out.size() / dt, e.t_cpu, e.t_enqueue, e.t_forward, e.t_mtp, e.t_adapt, e.n_swaps);
                if (spec) std::fprintf(stderr, "INFO spec %d: %ld rounds, accepted %ld of %ld drafts (%.1f%%), %.2f tokens per round\n", o.spec,
                                       st.rounds, st.accepted, st.drafted, 100.0 * st.accepted / std::max(1L, st.drafted),
                                       (double) out.size() / std::max(1L, st.rounds));
            }
        }
        if (!o.profile_out.empty()) e.save_profile(o.profile_out);
        if (!e.prof_ms_.empty()) {
            std::vector<std::pair<double, std::string>> v;
            double tot = 0;
            for (auto& kv : e.prof_ms_) { v.push_back({kv.second, kv.first}); tot += kv.second; }
            std::sort(v.rbegin(), v.rend());
            for (auto& x : v) std::fprintf(stderr, "PROF %8.2f ms %5.1f%%  n=%ld  %s\n", x.first, 100 * x.first / tot, e.prof_n_[x.second], x.second.c_str());
        }
    } catch (const std::exception& ex) {   // _Exit here too: the stdin reader may be running already
        std::fprintf(stderr, "ERR %s\n", ex.what());
        const std::string why = ex.what();
        const bool ram = dynamic_cast<const std::bad_alloc*>(&ex) || (why.find("cudaHostAlloc") != std::string::npos && why.find("out of memory") != std::string::npos);
        std::fflush(stdout); std::fflush(stderr);
        std::_Exit(ram ? 12 : 1);          // 12: the computer has too little RAM for this setup (the server says so and does not try again)
    }
    return 0;
}
