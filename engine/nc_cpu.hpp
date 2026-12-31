// engine/nc_cpu.hpp - routed experts that are not in VRAM, computed on the CPU from the GGUF's MXFP4 bytes
// (int8 activations on AVX-512BW or AVX2, the same quantization as the GPU kernels; a scalar float fallback elsewhere).
// Float accumulation, so a token's result does not depend on where its experts live (up to summation order).
#pragma once

#include <atomic>
#include <cstdint>
#include <thread>
#include <functional>
#include <memory>
#include <vector>

#include "nc_experts.hpp"
#include "nc_model.hpp"

namespace nc {

constexpr int MAXT_CPU = 16;   // rows per job
#ifndef NC_IDLE_SPIN_MS
#define NC_IDLE_SPIN_MS 50
#endif
constexpr int IDLE_SPIN_MS = NC_IDLE_SPIN_MS;   // threads without work spin this long, then sleep

struct CpuJob {
    // one MoE layer for T rows
    const uint8_t* pool = nullptr;   // host pool of repacked experts (nc_experts.hpp)
    const int* hslot = nullptr;      // [512]: the expert's first unit in the pool, -1 = computed by a card, skip
    const int* ids = nullptr;        // [T][10]
    const float* wts = nullptr;      // [T][10]
    const float* latent = nullptr;   // [T][768]
    float* out = nullptr;            // [T][768] (zeroed and written by run())
    int T = 0;
    ExpLayout lay;                   // how this layer's experts are stored
};

// the routed experts of one MoE layer that the CPU takes over from the cards while a prompt is read
struct PromptExpert { const uint8_t* w; int first, n; };   // the repacked expert; its picks are row[first .. first + n)
struct PromptJob {
    const PromptExpert* ex = nullptr; int n_ex = 0;
    const int* row = nullptr;        // [pick] the prompt row that chose the expert
    const float* wt = nullptr;       // [pick]
    const float* latent = nullptr;   // [T][768]
    float* out = nullptr;            // [T][768] (zeroed and written by run_prompt())
    int T = 0;
    ExpLayout lay;
};

// the CPU kernel set this build uses: "avx512", "avx2" or "scalar"
const char* cpu_path();

// out[i] = fp16(sum_g fp32(part[g][i])), i < n (n % 16 == 0): the host side of the prompt exchange
void xreduce_rows(const uint16_t* const* part, int G, uint16_t* out, size_t n);
// Q8_0 host sum: row layout [q: W int8 | d: W/32 fp16] (row_bytes = W + ((W/32*2 + 15) & ~15))
void xreduce_rows_q8(const uint8_t* const* part, int G, uint8_t* out, size_t nrows, int W, size_t row_bytes);

class CpuExperts {
public:
    CpuExperts(int threads, const std::vector<int>& cpus);   // cpus: pin worker i to cpus[i] when given
    ~CpuExperts();
    void run(const CpuJob& job);   // blocking; the caller's thread is worker 0
    void run_prompt(const PromptJob& job);          // blocking, like run()
    bool prompt_ok(const ExpLayout& lay) const;     // run_prompt() can compute experts stored this way
    void pin_caller();             // pin the calling thread (worker 0) to cpus[0]
    void run_fn(const std::function<void(int)>& f);   // f(worker id) on every worker, blocking; the caller is worker 0
    int threads() const { return n_; }
    long n_experts = 0;   // unique CPU experts computed so far
    double t_up = 0, t_bar = 0, t_down = 0, t_wait = 0;   // the caller thread's time per stage (seconds)

    bool mx4c_int8() const;          // the column-tiled layout is multiplied with 8-bit activations (the AVX2 kernel), not with floats
private:
    struct Task { int e; int nt; int t[MAXT_CPU]; float w[MAXT_CPU]; };
    void work(int id);
    void phase_up(int id);
    void phase_down(int id);
    int n_;
    std::vector<std::thread> th_;
    std::vector<int> cpus_;
    std::atomic<uint32_t> go_{0}, done_{0};
    std::atomic<int> asleep_{0};       // workers blocked in wait_go
    uint32_t wait_go(uint32_t seen);   // the next value of go_: spins, then sleeps when nothing came for a while
    void signal_go();
    std::atomic<bool> quit_{false};
    std::atomic<int> phase_{0};
    const CpuJob* job_ = nullptr;
    const std::function<void(int)>* fn_ = nullptr;
    std::vector<Task> tasks_;
    std::vector<float> h_;           // [task][t-in-task][4096]
    // int8 path (AVX-512BW or AVX2): activations as int8 blocks of 32 in pair order [b0 0..15 | b1 0..15 | b0 16..31 | b1 16..31]
    // with a per-pair scale vector [d0 x4, d1 x4, d0 x4, d1 x4]; the same quantization as the GPU kernels
    bool int8_ = true;
    std::vector<int8_t> xq_;         // [T][768]
    std::vector<float> xd_;          // [T][12][16]
    std::vector<int8_t> hq_;         // [task row][4096]
    std::vector<float> hd_;          // [task row][64][16]
    void phase_up_i8(int id);
    void phase_down_i8(int id);
    void phase_down_mx4c(int id);
    std::vector<int> h_off_;         // first h_ row of each task
    std::vector<uint32_t> nz_mask_;  // [task][FF_EXP/32]: union nonzero bitmask across task's tokens (MX4C down)
    std::vector<float> wout_;        // [n_][MAXT_CPU * LATENT]: per-worker private output accumulators (MX4C down)
    void barrier();
    std::atomic<int> bar_cnt_{0};
    std::atomic<int> bar_gen_{0};
    std::atomic<int> up_next_{0};
    std::atomic<int> dn_next_{0};
    struct PromptScratch;
    struct PromptScratchFree { void operator()(PromptScratch* p) const; };
    void prompt_task(const PromptJob& j, const PromptExpert& ex, int p0, int nt, PromptScratch& s);
    std::vector<std::unique_ptr<PromptScratch, PromptScratchFree>> pscr_;   // per worker
    std::vector<int8_t> pxq_; std::vector<float> pxd_; std::vector<int> pxc_;   // the chunk's latents as int8, their scales, 12 x their sums
    std::unique_ptr<std::atomic<uint8_t>[]> plk_;   // a lock per prompt row
};

}  // namespace nc
