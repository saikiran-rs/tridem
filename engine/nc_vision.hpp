// engine/nc_vision.hpp - NemoChonk's Pixtral vision tower (mmproj GGUF, llama.cpp "pixtral" layout) on one card.
//
// The tower runs when a picture arrives, in a device workspace the caller lends it (the engine lends a card's prompt
// scratch: the cold tail of its expert pool), so it keeps no VRAM between pictures.  Its weights stay in the mapped
// file and are uploaded tensor by tensor.  Activations, norms, attention and GEMMs are FP32 (cuBLAS SGEMM): the late
// layers carry an attention sink far past the FP16 range.
//
// Reading and resizing pictures is in nc_picture.hpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "nc_picture.hpp"
#include "nc_weights.hpp"

namespace nc {

struct VisionHP {
    int n_embd = 2048, n_ff = 6144, n_layer = 30, n_head = 16, d_head = 128;
    int patch = 14, merge = 2, max_size = 1540, n_out = 3072;
    float eps = 1e-5f, theta = 10000.f;
    float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    int factor() const { return patch * merge; }
};

struct VisOut { int nx = 0, ny = 0, n_out = 0; std::vector<float> embd; };   // ny * nx rows of n_out, row-major grid

class Vision {
public:
    explicit Vision(const std::string& mmproj_path);
    ~Vision();
    Vision(const Vision&) = delete;
    Vision& operator=(const Vision&) = delete;
    const VisionHP& hp() const { return hp_; }
    std::string describe() const;
    PictureSize size(int w, int h) const;                                // what the model sees a picture at
    bool shrink(int least) { if (hp_.max_size - hp_.factor() < least) return false; hp_.max_size -= hp_.factor(); return true; }   // the largest side, one cell less
    std::vector<float> patches(const Picture& p) const;                  // encode()'s input, for size(p.w, p.h)
    size_t need_bytes(int tw, int th) const;                             // device workspace for one picture
    // Runs the tower on stream st with workspace ws (>= need_bytes); the cuBLAS handle is set to st and to a slice of
    // ws.  The 30 blocks multiply FP16 inputs with FP32 accumulation (tensor cores; the residual stays FP32); the next
    // block's weights upload on a copy stream while this one computes.  Synchronous: returns with the rows on the host.
    void encode(const std::vector<float>& patches, int tw, int th, uint8_t* ws, size_t bytes, cudaStream_t st, cublasHandle_t blas, VisOut& out);
    double last_ms = 0, last_upload_ms = 0;

private:
    struct Lw { const Weight *an, *q, *k, *v, *o, *fn, *gate, *up, *down; };
    ModelFile g_;
    VisionHP hp_;
    const Weight *patch_ = nullptr, *ln_pre_ = nullptr, *pre_norm_ = nullptr, *merger_ = nullptr, *mm1_ = nullptr, *mm2_ = nullptr;
    std::vector<Lw> L_;
    size_t raw_max_ = 0;     // the largest non-F32 tensor (upload staging for the stem and the adapter)
    size_t layer_raw_ = 0;   // one block's 7 matrices, as stored (copy-stream staging, x2)
    int dev_ = -1;           // the copy stream and events belong to this card
    cudaStream_t cst_ = nullptr;
    cudaEvent_t ready_[2] = {nullptr, nullptr}, free_[2] = {nullptr, nullptr};
};

}  // namespace nc
