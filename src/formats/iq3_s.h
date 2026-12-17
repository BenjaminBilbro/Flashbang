#pragma once
#include "../simd.h"
#include "iq_grids.h"

namespace fb {

struct blk_iq3_s {
    uint16_t d;          // super-block scale (f16)
    uint8_t qs[64];      // low 8 bits of the grid indices
    uint8_t qh[8];       // their ninth bits
    uint8_t signs[32];   // a sign bit per element
    uint8_t scales[4];   // a 4-bit scale per 32
};
static_assert(sizeof(blk_iq3_s) == 110);

}

namespace FB_NS {

// group of 32 c: 8 x 9-bit indices (qs[8c+i] + bit i of qh[c]) into a 4-value grid, explicit signs
// signs[4c..4c+3], 4-bit scale: x = d * (1 + 2 sc) * grid * sign
struct IQ3_S {
    using B = blk_iq3_s;
    static constexpr Type id = T_IQ3_S;
    static constexpr int QK = 256, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }
    static FB_INLINE uint32_t grid(const B& b, int c, int i) { return iq3s_grid[b.qs[8 * c + i] | (b.qh[c] >> i & 1) << 8]; }
    static FB_INLINE float scale(const B& b, int c) { return f16(b.d) * (float)(1 + 2 * (b.scales[c / 2] >> 4 * (c & 1) & 15)); }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(1.5e-4f, 3e-4f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        for (int l = 0; l < 4; l++) {
            uint64_t g = grid(b, c, 2 * l) | (uint64_t)grid(b, c, 2 * l + 1) << 32;
            uint8_t sg = b.signs[4 * c + l];
            for (int j = 0; j < 8; j++) {
                int v = (int)(g >> 8 * j & 255);
                q[8 * l + j] = (int8_t)(sg >> j & 1 ? -v : v);
            }
        }

        for (int l = 0; l < 8; l++)
            s[l] = scale(b, c);
    }

    // the float of a block that its integer sub-block scales multiply (gemm.h mk_i8b)
    static FB_INLINE float dsb(const B& b) { return f16(b.d); }
#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        const uint8_t* sg = b.signs + 4 * c;
        __m128i g0 = _mm_setr_epi32(grid(b, c, 0), grid(b, c, 1), grid(b, c, 2), grid(b, c, 3));
        __m128i g1 = _mm_setr_epi32(grid(b, c, 4), grid(b, c, 5), grid(b, c, 6), grid(b, c, 7));
        __m128i x0 = _mm_set_epi64x(kSignBytes8.v[sg[1]], kSignBytes8.v[sg[0]]),
                x1 = _mm_set_epi64x(kSignBytes8.v[sg[3]], kSignBytes8.v[sg[2]]);
        q[0] = _mm_sub_epi8(_mm_xor_si128(g0, x0), x0);
        q[1] = _mm_sub_epi8(_mm_xor_si128(g1, x1), x1);
        s[0] = s[1] = _mm_set1_ps(scale(b, c));
    }

    // gemm.h mk_i8b: |q| (the grid), +-1 signs, the integer scale 1 + 2 sc (x = dsb * that * grid * sign)
    static FB_INLINE void dec128u(const B& b, int c, __m128i* u, __m128i* g, __m128i* sc) {   // group c of 32
        const uint8_t* sg = b.signs + 4 * c;
        const __m128i one = _mm_set1_epi8(1);
        u[0] = _mm_setr_epi32(grid(b, c, 0), grid(b, c, 1), grid(b, c, 2), grid(b, c, 3));
        u[1] = _mm_setr_epi32(grid(b, c, 4), grid(b, c, 5), grid(b, c, 6), grid(b, c, 7));
        g[0] = _mm_or_si128(_mm_set_epi64x(kSignBytes8.v[sg[1]], kSignBytes8.v[sg[0]]), one);
        g[1] = _mm_or_si128(_mm_set_epi64x(kSignBytes8.v[sg[3]], kSignBytes8.v[sg[2]]), one);
        sc[0] = sc[1] = _mm_load_si128((const __m128i*)kOdd16.v[b.scales[c / 2] >> 4 * (c & 1) & 15]);
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        const uint8_t* sg = b.signs + 4 * c;
        __m256i g = _mm256_setr_epi32(grid(b, c, 0), grid(b, c, 1), grid(b, c, 2), grid(b, c, 3), grid(b, c, 4), grid(b, c, 5),
                                      grid(b, c, 6), grid(b, c, 7));
        __m256i x = _mm256_set_epi64x(kSignBytes8.v[sg[3]], kSignBytes8.v[sg[2]], kSignBytes8.v[sg[1]], kSignBytes8.v[sg[0]]);
        q = _mm256_sub_epi8(_mm256_xor_si256(g, x), x);
        s = _mm256_set1_ps(scale(b, c));
    }

    // gemm.h mk_i8b (AVX2): as dec128u, the signs from their bits (a gather of the grid was slower on Zen 3)
    static FB_INLINE void dec256u(const B& b, int c, __m256i& u, __m256i& g, __m256i& sc) {
        u = _mm256_setr_epi32(grid(b, c, 0), grid(b, c, 1), grid(b, c, 2), grid(b, c, 3), grid(b, c, 4), grid(b, c, 5), grid(b, c, 6),
                              grid(b, c, 7));
        uint32_t sg;
        memcpy(&sg, b.signs + 4 * c, 4);
        g = _mm256_or_si256(bits_to_bytes(sg), _mm256_set1_epi8(1));
        sc = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kOdd16.v[b.scales[c / 2] >> 4 * (c & 1) & 15]));
    }
#endif
};

}
