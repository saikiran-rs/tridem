// engine/nc_cpu_prompt.inc - routed experts of a whole prompt chunk on the CPU (included by nc_cpu.cpp inside namespace nc).
//
// Decode asks for a few rows of a few experts; a prompt asks for tens to hundreds of rows of each.  Here a tile of the
// matrix (32 columns) is unpacked once into bytes, four columns of a row side by side, and multiplied with every row that
// chose the expert: a broadcast of four activations against 16 (AVX-512) or 8 (AVX2) matrix rows per instruction, sums in
// 16 bits, then one scaling per tile.  The number formats are those of the cards' prompt kernels: 8-bit activations with
// one scale per 32 values.

#if defined(NC_I8)
namespace {
#if defined(NC_I8_AVX512)
using VI = __m512i; using VF = __m512;
constexpr int VB = 64;                      // bytes per vector
inline VI v_load(const void* p) { return _mm512_loadu_si512(p); }
inline void v_store(void* p, VI a) { _mm512_storeu_si512(p, a); }
inline VI v_zero() { return _mm512_setzero_si512(); }
inline VI v_b32(int x) { return _mm512_set1_epi32(x); }
inline VI v_b8(int x) { return _mm512_set1_epi8((char) x); }
inline VI v_b16(int x) { return _mm512_set1_epi16((short) x); }
inline VI v_mub(VI u, VI s) { return _mm512_maddubs_epi16(u, s); }
inline VI v_a16(VI a, VI b) { return _mm512_add_epi16(a, b); }
inline VI v_a32(VI a, VI b) { return _mm512_add_epi32(a, b); }
inline VI v_s32(VI a, VI b) { return _mm512_sub_epi32(a, b); }
inline VI v_m16(VI a, VI b) { return _mm512_madd_epi16(a, b); }
inline VI v_and(VI a, VI b) { return _mm512_and_si512(a, b); }
inline VI v_srl4(VI a) { return _mm512_srli_epi16(a, 4); }
inline VI v_shuf(VI t, VI i) { return _mm512_shuffle_epi8(t, i); }
inline VI v_ul8(VI a, VI b) { return _mm512_unpacklo_epi8(a, b); }
inline VI v_uh8(VI a, VI b) { return _mm512_unpackhi_epi8(a, b); }
inline VI v_ul16(VI a, VI b) { return _mm512_unpacklo_epi16(a, b); }
inline VI v_uh16(VI a, VI b) { return _mm512_unpackhi_epi16(a, b); }
inline VI v_ul32(VI a, VI b) { return _mm512_unpacklo_epi32(a, b); }
inline VI v_uh32(VI a, VI b) { return _mm512_unpackhi_epi32(a, b); }
inline VI v_ul64(VI a, VI b) { return _mm512_unpacklo_epi64(a, b); }
inline VI v_uh64(VI a, VI b) { return _mm512_unpackhi_epi64(a, b); }
inline VI v_tab(__m128i t) { return _mm512_broadcast_i32x4(t); }
inline VF v_cvt(VI a) { return _mm512_cvtepi32_ps(a); }
inline VF v_bf(float x) { return _mm512_set1_ps(x); }
inline VF v_loadf(const float* p) { return _mm512_loadu_ps(p); }
inline void v_storef(float* p, VF a) { _mm512_storeu_ps(p, a); }
inline VF v_mul(VF a, VF b) { return _mm512_mul_ps(a, b); }
inline VF v_addf(VF a, VF b) { return _mm512_add_ps(a, b); }
inline VF v_fma(VF a, VF b, VF c) { return _mm512_fmadd_ps(a, b, c); }
// lane l = the 16 bytes at p + l * step
inline VI v_lanes(const uint8_t* p, size_t step) {
    __m512i v = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*) p));
    v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*) (p + step)), 1);
    v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*) (p + 2 * step)), 2);
    return _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*) (p + 3 * step)), 3);
}
// 2^(e - 128) for VB / 4 scale bytes (0 and 1: too small to matter, 0)
inline VF v_e8m0(const uint8_t* p) {
    const __m128i e = _mm_subs_epu8(_mm_loadu_si128((const __m128i*) p), _mm_set1_epi8(1));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(e), 23));
}
#else
using VI = __m256i; using VF = __m256;
constexpr int VB = 32;
inline VI v_load(const void* p) { return _mm256_loadu_si256((const __m256i*) p); }
inline void v_store(void* p, VI a) { _mm256_storeu_si256((__m256i*) p, a); }
inline VI v_zero() { return _mm256_setzero_si256(); }
inline VI v_b32(int x) { return _mm256_set1_epi32(x); }
inline VI v_b8(int x) { return _mm256_set1_epi8((char) x); }
inline VI v_b16(int x) { return _mm256_set1_epi16((short) x); }
inline VI v_mub(VI u, VI s) { return _mm256_maddubs_epi16(u, s); }
inline VI v_a16(VI a, VI b) { return _mm256_add_epi16(a, b); }
inline VI v_a32(VI a, VI b) { return _mm256_add_epi32(a, b); }
inline VI v_s32(VI a, VI b) { return _mm256_sub_epi32(a, b); }
inline VI v_m16(VI a, VI b) { return _mm256_madd_epi16(a, b); }
inline VI v_and(VI a, VI b) { return _mm256_and_si256(a, b); }
inline VI v_srl4(VI a) { return _mm256_srli_epi16(a, 4); }
inline VI v_shuf(VI t, VI i) { return _mm256_shuffle_epi8(t, i); }
inline VI v_ul8(VI a, VI b) { return _mm256_unpacklo_epi8(a, b); }
inline VI v_uh8(VI a, VI b) { return _mm256_unpackhi_epi8(a, b); }
inline VI v_ul16(VI a, VI b) { return _mm256_unpacklo_epi16(a, b); }
inline VI v_uh16(VI a, VI b) { return _mm256_unpackhi_epi16(a, b); }
inline VI v_ul32(VI a, VI b) { return _mm256_unpacklo_epi32(a, b); }
inline VI v_uh32(VI a, VI b) { return _mm256_unpackhi_epi32(a, b); }
inline VI v_ul64(VI a, VI b) { return _mm256_unpacklo_epi64(a, b); }
inline VI v_uh64(VI a, VI b) { return _mm256_unpackhi_epi64(a, b); }
inline VI v_tab(__m128i t) { return _mm256_broadcastsi128_si256(t); }
inline VF v_cvt(VI a) { return _mm256_cvtepi32_ps(a); }
inline VF v_bf(float x) { return _mm256_set1_ps(x); }
inline VF v_loadf(const float* p) { return _mm256_loadu_ps(p); }
inline void v_storef(float* p, VF a) { _mm256_storeu_ps(p, a); }
inline VF v_mul(VF a, VF b) { return _mm256_mul_ps(a, b); }
inline VF v_addf(VF a, VF b) { return _mm256_add_ps(a, b); }
inline VF v_fma(VF a, VF b, VF c) { return _mm256_fmadd_ps(a, b, c); }
inline VI v_lanes(const uint8_t* p, size_t step) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) p)), _mm_loadu_si128((const __m128i*) (p + step)), 1);
}
inline VF v_e8m0(const uint8_t* p) {
    const __m128i e = _mm_subs_epu8(_mm_loadl_epi64((const __m128i*) p), _mm_set1_epi8(1));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(e), 23));
}
#endif
constexpr int VR = VB / 4;                  // matrix rows per vector
constexpr int VL = VB / 16;                 // 128-bit lanes
constexpr int PT_ROWS = 32;                 // prompt rows per task: their activations fit the L2 cache
constexpr int UPV = 32 / VR;                // vectors per 32 matrix rows

inline float hmax256(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
}
// 32 floats -> int8 in order, scale max|x| / 127
inline __m256i q32(const float* x, float* d) {
    const __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8), v2 = _mm256_loadu_ps(x + 16), v3 = _mm256_loadu_ps(x + 24);
    const __m256 sg = _mm256_set1_ps(-0.0f);
    const float am = hmax256(_mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sg, v0), _mm256_andnot_ps(sg, v1)),
                                           _mm256_max_ps(_mm256_andnot_ps(sg, v2), _mm256_andnot_ps(sg, v3))));
    *d = am / 127.f;
    if (!(am > 0.f)) return _mm256_setzero_si256();
    const __m256 inv = _mm256_set1_ps(127.f / am);
    const __m256i i01 = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv)), _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv)));
    const __m256i i23 = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, inv)), _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv)));
    return _mm256_permutevar8x32_epi32(_mm256_packs_epi16(i01, i23), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

// 32 rows x 32 columns of a row-major MXFP4 half (rows `stride` bytes apart) as code + 12, [quad of columns][row vector]
inline void up_tile(const uint8_t* q, size_t stride, VI* W) {
    const VI tab = v_tab(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0)), m4 = v_b8(15);
    for (int v = 0; v < UPV; ++v) {
        const uint8_t* p = q + (size_t) (v * VR) * stride;
        const VI a = v_lanes(p, 4 * stride), b = v_lanes(p + stride, 4 * stride), c = v_lanes(p + 2 * stride, 4 * stride), d = v_lanes(p + 3 * stride, 4 * stride);
        const VI ab0 = v_ul32(a, b), ab1 = v_uh32(a, b), cd0 = v_ul32(c, d), cd1 = v_uh32(c, d);
        const VI k[4] = {v_ul64(ab0, cd0), v_uh64(ab0, cd0), v_ul64(ab1, cd1), v_uh64(ab1, cd1)};
        for (int i = 0; i < 4; ++i) {   // low nibbles: columns 0-15, high nibbles: 16-31
            W[i * UPV + v] = v_shuf(tab, v_and(k[i], m4));
            W[(4 + i) * UPV + v] = v_shuf(tab, v_and(v_srl4(k[i]), m4));
        }
    }
}
// scale bytes of 32 rows x 24 blocks (rows 24 bytes apart) as floats [block][32 rows]
inline void up_scales(const uint8_t* s, float* ws) {
    alignas(64) uint8_t t[24][32];
    for (int h = 0; h < 2; ++h) for (int c = 0; c < 24; c += 8) {
        __m128i r[16];
        for (int i = 0; i < 16; ++i) r[i] = _mm_loadl_epi64((const __m128i*) (s + (size_t) (h * 16 + i) * 24 + c));
        __m128i a[8], b[8];
        for (int i = 0; i < 8; ++i) a[i] = _mm_unpacklo_epi8(r[i], r[i + 8]);                                       // rows i, i + 8 interleaved
        for (int i = 0; i < 4; ++i) { b[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 4]); b[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 4]); }   // rows i, i+4, i+8, i+12
        __m128i d[8];
        for (int j = 0; j < 2; ++j) {   // columns 4 j .. 4 j + 3
            const __m128i e0 = _mm_unpacklo_epi8(b[j], b[4 + j]), e1 = _mm_unpackhi_epi8(b[j], b[4 + j]);           // rows 0,2,4,.. of columns (4j, 4j+1), (4j+2, 4j+3)
            const __m128i f0 = _mm_unpacklo_epi8(b[2 + j], b[6 + j]), f1 = _mm_unpackhi_epi8(b[2 + j], b[6 + j]);   // rows 1,3,5,..
            const __m128i g0 = _mm_unpacklo_epi8(e0, f0), g1 = _mm_unpackhi_epi8(e0, f0), g2 = _mm_unpacklo_epi8(e1, f1), g3 = _mm_unpackhi_epi8(e1, f1);
            d[4 * j] = g0; d[4 * j + 1] = g1; d[4 * j + 2] = g2; d[4 * j + 3] = g3;
        }
        for (int j = 0; j < 8; ++j) _mm_store_si128((__m128i*) (t[c + j] + h * 16), d[j]);
    }
    for (int c = 0; c < 24; ++c) for (int v = 0; v < UPV; ++v) v_storef(ws + c * 32 + v * VR, v_e8m0(t[c] + v * VR));
}
// acc[0..32) += W x for one row's block of 32 activations: x as 8 quads, comp = 12 sum(x), d its scale, ws the matrix rows' scales
inline void up_row(const VI* W, const int8_t* x, int comp, float d, const float* ws, float* acc) {
    const VI one = v_b16(1);
    VI s[UPV];
    int xw[8]; std::memcpy(xw, x, 32);
    for (int g = 0; g < 2; ++g) {   // four quads stay below 2^15: 4 x 2 x 24 x 127
        VI a[UPV];
        for (int q = 0; q < 4; ++q) {
            const VI b = v_b32(xw[4 * g + q]);
            for (int v = 0; v < UPV; ++v) { const VI m = v_mub(W[(4 * g + q) * UPV + v], b); a[v] = q ? v_a16(a[v], m) : m; }
        }
        for (int v = 0; v < UPV; ++v) { const VI m = v_m16(a[v], one); s[v] = g ? v_a32(s[v], m) : m; }
    }
    const VI cv = v_b32(comp); const VF dv = v_bf(d);
    for (int v = 0; v < UPV; ++v) v_storef(acc + v * VR, v_fma(v_mul(v_cvt(v_s32(s[v], cv)), dv), v_loadf(ws + v * VR), v_loadf(acc + v * VR)));
}

// The column-tiled down half: a tile is 32 columns x 256 rows; a strip of it is VB columns' bytes = 2 VB rows = 8 vectors.
constexpr int DNS = 128 / VB;               // strips per tile
constexpr int DNV = 8 * DNS;                // row vectors per tile
// position of a tile's row vector element (strip s, odd rows o, part u, lane l, i) -> row
inline int dn_row(int vec, int el) { const int s = vec / 8, o = (vec % 8) / 4, u = vec % 4, l = el / 4, i = el % 4; return 2 * (s * VB + 16 * l + 4 * u + i) + o; }
struct DnPerm {
    int dw[64];                             // scale quads: vector order <- [16-byte group][even 0-3, even 4-7, odd 0-3, odd 4-7]
    int pos[256];                           // row -> float index in vector order
    DnPerm() {
        for (int v = 0; v < DNV; ++v) for (int l = 0; l < VL; ++l) {
            const int r = dn_row(v, 4 * l), m = r >> 1, o = r & 1;   // m .. m + 3, a multiple of 4
            dw[v * VL + l] = (m / 8) * 4 + o * 2 + (m / 4 & 1);
        }
        for (int v = 0; v < DNV; ++v) for (int e = 0; e < VR; ++e) pos[dn_row(v, e)] = v * VR + e;
    }
};
const DnPerm DNP;
inline void dn_tile(const uint8_t* cd, const uint8_t* sp, VI* W, float* ws) {   // W[quad][row vector] codes, ws[256] in vector order
    const VI tab = v_tab(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)), m4 = v_b8(15);
    for (int q = 0; q < 8; ++q) for (int s = 0; s < DNS; ++s) {
        const uint8_t* p = cd + (size_t) q * 512 + (size_t) s * VB;
        const VI a = v_load(p), b = v_load(p + 128), c = v_load(p + 256), d = v_load(p + 384);
        const VI ab0 = v_ul8(a, b), ab1 = v_uh8(a, b), cd0 = v_ul8(c, d), cd1 = v_uh8(c, d);
        const VI k[4] = {v_ul16(ab0, cd0), v_uh16(ab0, cd0), v_ul16(ab1, cd1), v_uh16(ab1, cd1)};
        VI* w = W + q * DNV + s * 8;
        for (int u = 0; u < 4; ++u) { w[u] = v_shuf(tab, v_and(k[u], m4)); w[4 + u] = v_shuf(tab, v_and(v_srl4(k[u]), m4)); }
    }
    alignas(64) uint32_t in[64], out[64];
    const __m128i de = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (int i = 0; i < 16; ++i) _mm_store_si128((__m128i*) (in + 4 * i), _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*) (sp + 16 * i)), de));
    for (int i = 0; i < 64; ++i) out[i] = in[DNP.dw[i]];
    for (int v = 0; v < DNV; ++v) v_storef(ws + v * VR, v_e8m0((const uint8_t*) out + v * VR));
}
// acc[0..256) += W h for one row's block of 32 activations 0..127: quads that are all zero are skipped
inline void dn_row_mul(const VI* W, const uint8_t* h, unsigned mask, float d, const float* ws, float* acc) {
    const VI one = v_b16(1); const VF dv = v_bf(d);
    int hw[8]; std::memcpy(hw, h, 32);
    for (int s = 0; s < DNS; ++s) {
        VI a0 = v_zero(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (unsigned m = mask; m; m &= m - 1) {   // eight quads stay below 2^15: 8 x 2 x 12 x 127
            const int q = __builtin_ctz(m);
            const VI b = v_b32(hw[q]);
            const VI* w = W + q * DNV + s * 8;
            a0 = v_a16(a0, v_mub(b, w[0])); a1 = v_a16(a1, v_mub(b, w[1])); a2 = v_a16(a2, v_mub(b, w[2])); a3 = v_a16(a3, v_mub(b, w[3]));
            a4 = v_a16(a4, v_mub(b, w[4])); a5 = v_a16(a5, v_mub(b, w[5])); a6 = v_a16(a6, v_mub(b, w[6])); a7 = v_a16(a7, v_mub(b, w[7]));
        }
        const float* w = ws + s * 8 * VR; float* o = acc + s * 8 * VR;
        auto put = [&](int v, VI a) { v_storef(o + v * VR, v_fma(v_mul(v_cvt(v_m16(a, one)), dv), v_loadf(w + v * VR), v_loadf(o + v * VR))); };
        put(0, a0); put(1, a1); put(2, a2); put(3, a3); put(4, a4); put(5, a5); put(6, a6); put(7, a7);
    }
}
}  // namespace

struct CpuExperts::PromptScratch {
    alignas(64) int8_t x[LATENT / 32][PT_ROWS][32];         // the task's activations, block by block
    float xd[LATENT / 32][PT_ROWS]; int xc[LATENT / 32][PT_ROWS];
    alignas(64) float up[PT_ROWS][32];
    alignas(64) uint8_t h[FF_EXP / 32][PT_ROWS][32];
    float hd[FF_EXP / 32][PT_ROWS]; uint8_t hm[FF_EXP / 32][PT_ROWS];
    alignas(64) float acc[PT_ROWS][256];
    alignas(64) float out[PT_ROWS][LATENT];
    alignas(64) float ws[LATENT / 32 * 32];
    alignas(64) float dws[256];
    alignas(64) VI w[8 * DNV > 8 * UPV ? 8 * DNV : 8 * UPV];
};
void CpuExperts::PromptScratchFree::operator()(PromptScratch* p) const { delete p; }

bool CpuExperts::prompt_ok(const ExpLayout& l) const { return int8_ && l.up == EF_MXFP4 && l.down == EF_MXFP4 && l.mx4c_down; }

void CpuExperts::prompt_task(const PromptJob& j, const PromptExpert& ex, int p0, int nt, PromptScratch& s) {
    constexpr int XB = LATENT / 32, HB = FF_EXP / 32;
    for (int k = 0; k < nt; ++k) {
        const size_t r = (size_t) j.row[p0 + k];
        for (int b = 0; b < XB; ++b) {
            _mm256_store_si256((__m256i*) s.x[b][k], _mm256_loadu_si256((const __m256i*) (pxq_.data() + r * LATENT + b * 32)));
            s.xd[b][k] = pxd_[r * XB + (size_t) b]; s.xc[b][k] = pxc_[r * XB + (size_t) b];
        }
    }
    // up: 32 matrix rows at a time are one block of 32 activations for the down half
    const uint8_t* up = ex.w; const uint8_t* us = ex.w + MX_SC;
    constexpr size_t RB = (size_t) XB * 16;
    for (int hb = 0; hb < HB; ++hb) {
        const uint8_t* q = up + (size_t) hb * 32 * RB;
        up_scales(us + (size_t) hb * 32 * XB, s.ws);
        std::memset(s.up, 0, sizeof(float) * 32 * (size_t) nt);
        for (int b = 0; b < XB; ++b) {
            for (int i = 0; i < 8; ++i) _mm_prefetch((const char*) (q + 32 * RB + (size_t) b * 512 + (size_t) i * 64), _MM_HINT_T1);
            up_tile(q + (size_t) b * 16, RB, s.w);
            for (int k = 0; k < nt; ++k) up_row(s.w, s.x[b][k], s.xc[b][k], s.xd[b][k], s.ws + b * 32, s.up[k]);
        }
        for (int k = 0; k < nt; ++k) {
            relu2c_rows(s.up[k], 32);
            const __m256i v = q32(s.up[k], &s.hd[hb][k]);
            _mm256_store_si256((__m256i*) s.h[hb][k], v);
            s.hm[hb][k] = (uint8_t) ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, _mm256_setzero_si256())));
        }
    }
    const uint8_t* dn = ex.w + j.lay.dn_off();
    for (int rt = 0; rt < LATENT / 256; ++rt) {
        std::memset(s.acc, 0, sizeof(float) * 256 * (size_t) nt);
        for (int hb = 0; hb < HB; ++hb) {
            const size_t tile = (size_t) hb * 3 + (size_t) rt;
            const uint8_t* cd = dn + tile * 4096;
            for (int i = 0; i < 64; ++i) _mm_prefetch((const char*) (cd + 3 * 4096 + i * 64), _MM_HINT_T1);
            dn_tile(cd, dn + MX_SC + tile * 256, s.w, s.dws);
            for (int k = 0; k < nt; ++k) if (s.hm[hb][k]) dn_row_mul(s.w, s.h[hb][k], s.hm[hb][k], s.hd[hb][k], s.dws, s.acc[k]);
        }
        for (int k = 0; k < nt; ++k) {
            const float w = j.wt[p0 + k];
            float* o = s.out[k] + rt * 256; const float* a = s.acc[k];
            for (int r = 0; r < 256; ++r) o[r] = w * a[DNP.pos[r]];
        }
    }
    for (int k = 0; k < nt; ++k) {   // several experts add to a row: one at a time
        const int r = j.row[p0 + k];
        std::atomic<uint8_t>& lk = plk_[(size_t) r];
        while (lk.exchange(1, std::memory_order_acquire)) while (lk.load(std::memory_order_relaxed)) _mm_pause();
        float* o = j.out + (size_t) r * LATENT;
        for (int i = 0; i < LATENT; i += VR) v_storef(o + i, v_addf(v_loadf(o + i), v_loadf(s.out[k] + i)));
        lk.store(0, std::memory_order_release);
    }
}

void CpuExperts::run_prompt(const PromptJob& j) {
    constexpr int XB = LATENT / 32, GR = 32;
    if ((int) pxd_.size() < j.T * XB) {
        pxq_.resize((size_t) j.T * LATENT); pxd_.resize((size_t) j.T * XB); pxc_.resize((size_t) j.T * XB);
        plk_.reset(new std::atomic<uint8_t>[(size_t) j.T]);
        for (int t = 0; t < j.T; ++t) plk_[(size_t) t].store(0);
    }
    if (pscr_.empty()) for (int i = 0; i < n_; ++i) pscr_.emplace_back(new PromptScratch);
    struct Part { int ex, p0, nt; };
    std::vector<Part> parts;
    for (int i = 0; i < j.n_ex; ++i) {
        const int n = j.ex[i].n, np = (n + PT_ROWS - 1) / PT_ROWS;
        for (int p = 0; p < np; ++p) { const int a = (int) ((long) n * p / np), b = (int) ((long) n * (p + 1) / np); parts.push_back({i, j.ex[i].first + a, b - a}); }
    }
    std::stable_sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.nt > b.nt; });   // the small ones level the end
    std::atomic<int> nrow{0}, npart{0};
    const std::function<void(int)> f = [&](int id) {
        for (;;) {
            const int r0 = nrow.fetch_add(GR);
            if (r0 >= j.T) break;
            const int r1 = std::min(j.T, r0 + GR);
            std::memset(j.out + (size_t) r0 * LATENT, 0, sizeof(float) * (size_t) (r1 - r0) * LATENT);
            for (int r = r0; r < r1; ++r) for (int b = 0; b < XB; ++b) {
                const __m256i v = q32(j.latent + (size_t) r * LATENT + b * 32, &pxd_[(size_t) r * XB + (size_t) b]);
                _mm256_storeu_si256((__m256i*) (pxq_.data() + (size_t) r * LATENT + b * 32), v);
                const __m256i s4 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), v), _mm256_set1_epi16(1));
                __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
                s2 = _mm_add_epi32(s2, _mm_unpackhi_epi64(s2, s2));
                pxc_[(size_t) r * XB + (size_t) b] = 12 * (_mm_cvtsi128_si32(s2) + _mm_extract_epi32(s2, 1));
            }
        }
        barrier();
        PromptScratch& s = *pscr_[(size_t) id];
        for (;;) {
            const int q = npart.fetch_add(1);
            if (q >= (int) parts.size()) break;
            prompt_task(j, j.ex[parts[(size_t) q].ex], parts[(size_t) q].p0, parts[(size_t) q].nt, s);
        }
    };
    run_fn(f);
}
#else
struct CpuExperts::PromptScratch {};
void CpuExperts::PromptScratchFree::operator()(PromptScratch* p) const { delete p; }
bool CpuExperts::prompt_ok(const ExpLayout&) const { return false; }
void CpuExperts::prompt_task(const PromptJob&, const PromptExpert&, int, int, PromptScratch&) {}
void CpuExperts::run_prompt(const PromptJob&) {}
#endif
