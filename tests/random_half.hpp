// random expert halves in every format, and their weights from the reference decoder (cpu_check.cpp, gpu_check.cu)
#pragma once
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "nc_experts.hpp"
#include "nc_weights.hpp"
using namespace nc;

// random GGUF blocks of one half in the given format, as the engine stores them
static const uint32_t GGML_OF[N_EXP_FMT] = {GGUF_MXFP4, GGUF_IQ3_XXS, GGUF_IQ3_S, GGUF_Q3_K, GGUF_IQ2_S, GGUF_Q2_K, GGUF_IQ2_XS, GGUF_IQ2_XXS, GGUF_IQ1_S};
static const char* NAME[N_EXP_FMT] = {"MXFP4", "IQ3_XXS", "IQ3_S", "Q3_K", "IQ2_S", "Q2_K", "IQ2_XS", "IQ2_XXS", "IQ1_S"};
static std::vector<uint8_t> random_half(int f, std::mt19937& rng, bool odd) {
    static const int SRC[N_EXP_FMT] = {17, 98, 110, 110, 82, 84, 74, 66, 50}, DOFF[N_EXP_FMT] = {0, 0, 0, 108, 0, 80, 0, 0, 0};
    const int64_t n = f == EF_MXFP4 ? HALF_BLK : HALF_SB;
    std::vector<uint8_t> src((size_t) n * SRC[f]), dst((size_t) half_bytes(f) + 64);
    for (size_t i = 0; i + 4 <= src.size(); i += 4) { const uint32_t v = rng(); std::memcpy(&src[i], &v, 4); }
    for (int64_t i = 0; i < n; ++i) {
        uint8_t* x = &src[(size_t) i * SRC[f]];
        if (f == EF_MXFP4) { x[0] = odd ? (uint8_t) (rng() % 3) : (uint8_t) (118 + rng() % 9); continue; }
        for (int k = 0; k < (f == EF_Q2K ? 2 : 1); ++k) { const uint16_t d = (uint16_t) ((8 + rng() % 5) << 10 | (rng() & 1023) | (odd ? rng() & 0x8000u : 0u)); std::memcpy(x + DOFF[f] + 2 * k, &d, 2); }
    }
    repack_half(f, src.data(), dst.data());
    return dst;
}
static std::vector<float> floats(int f, const uint8_t* half) {
    std::vector<float> w((size_t) HALF_BLK * 32); for (int64_t b = 0; b < HALF_BLK; ++b) half_block_f32(f, half, b, &w[(size_t) b * 32]); return w;
}
