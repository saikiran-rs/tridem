// engine/nc_model.hpp - Mistral 5 Nano (mistralai NemoChonk-Nano-95B-A7B-Preview) geometry, as the unsloth GGUF
// (llama.cpp arch "nemochonk", PRs #35028 + #35052) stores it, and how tridem-engine splits it over the cards.
//
// 40 blocks: 32 gated-delta-product (GDP) mixers, 8 NoPE multi-query attention (MQA) mixers with a DSA lightning
// indexer; 28 latent MoE FFNs (512 MXFP4 experts, top 10, sigmoid + score bias, x3.16, shortcut routing read BEFORE
// the mixer), 4 dense ReLU^2 FFNs, 8 blocks without an FFN.  3 static hyper-connection streams.
#pragma once

#include <cmath>
#include <cstdint>

namespace nc {

constexpr int N_EMBD = 3072;
constexpr int N_LAYER = 40;
constexpr int N_STREAM = 3;
constexpr int N_VOCAB = 262144;
constexpr float RMS_EPS = 1e-5f;
constexpr float LN_EPS = 1e-6f;
constexpr float RELU_CLAMP = 16.0f;

// GDP
constexpr int GDP_H = 24, GDP_D = 128, GDP_V = 64, GDP_R = 3, GDP_CONV = 4;
constexpr int GDP_CH = GDP_H * (GDP_D + GDP_R * (GDP_D + GDP_V));   // 16896 conv channels
constexpr int GDP_INNER = GDP_H * GDP_V;                             // 1536

// MQA
constexpr int MQA_H = 16, MQA_D = 256;
constexpr int IDX_H = 4, IDX_D = 128, IDX_TOPK = 2048;

// FFN
constexpr int FF_DENSE = 12288;
constexpr int N_EXPERT = 512, N_USED = 10, FF_EXP = 4096, LATENT = 768;
constexpr float EXP_SCALE = 3.16f;
constexpr int FF_SHARED = 4096;

// MXFP4 block: 1 e8m0 scale byte + 16 bytes of e2m1 nibbles (low nibbles = values 0..15, high = 16..31)
constexpr int MXFP4_BLOCK = 32, MXFP4_BYTES = 17;
constexpr int64_t EXP_UP_BYTES = (int64_t) FF_EXP * (LATENT / 32) * MXFP4_BYTES;     // 1,671,168
constexpr int64_t EXP_DOWN_BYTES = (int64_t) LATENT * (FF_EXP / 32) * MXFP4_BYTES;   // 1,671,168
constexpr int64_t EXP_BYTES = EXP_UP_BYTES + EXP_DOWN_BYTES;   // how they are stored: nc_experts.hpp

enum Mixer : uint8_t { MIX_GDP, MIX_MQA };
enum Ffn : uint8_t { FFN_NONE, FFN_DENSE, FFN_MOE };

inline Mixer mixer_of(int il) {
    switch (il) { case 3: case 7: case 12: case 17: case 22: case 27: case 32: case 36: return MIX_MQA; default: return MIX_GDP; }
}
inline Ffn ffn_of(int il) {
    switch (il) {
        case 2: case 6: case 11: case 16: case 21: case 26: case 31: case 35: return FFN_NONE;
        case 0: case 1: case 38: case 39: return FFN_DENSE;
        default: return FFN_MOE;
    }
}

// tensor parallel over the cards
constexpr int MAX_CARDS = 4;
inline int split_begin(int n, int parts, int p) { return (int) ((int64_t) n * p / parts); }
inline int split_len(int n, int parts, int p) { return split_begin(n, parts, p + 1) - split_begin(n, parts, p); }


// coupled sampling noise: the target sampler (host) and the draft picker (device) use the same Gumbel(0,1) draw for
// (seed, position, token id), so a draft matches the target's sample whenever the two agree on the argmax.
#ifdef __CUDACC__
#define NC_HD __host__ __device__
#else
#define NC_HD
#endif
NC_HD inline uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
NC_HD inline float gumbel_noise(uint64_t seed, int pos, int id) {
    const uint64_t h = mix64(seed ^ mix64(((uint64_t) (uint32_t) pos << 32) | (uint32_t) id));
    const float u = ((float) (h >> 40) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

}  // namespace nc
