#pragma once
#include "../simd.h"

namespace fb {

struct blk_q4_K {
    uint16_t d, dmin;     // super-block scale and min scale (f16)
    uint8_t scales[12];   // 8 6-bit (scale, min) pairs
    uint8_t qs[128];      // 4-bit quants
};
static_assert(sizeof(blk_q4_K) == 144);

}

namespace FB_NS {

// 6-bit (scale, min) pair j of the 12-byte K-quant scale block
FB_INLINE void scale_min_k4(const uint8_t* q, int j, int& sc, int& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 15) | (q[j - 4] >> 6) << 4;
        mn = (q[j + 4] >> 4) | (q[j] >> 6) << 4;
    }
}
#if FB_ISA >= FB_AVX2

// gemm.h mk_i8b: the 8 mins of a K-quant scale block against the activations' 16 group sums (Q8_K bsums), as int32
FB_INLINE __m256i min256_k4(const uint8_t* q, const int16_t* bsums) {
    uint32_t v[3];
    memcpy(v, q, 12);
    const uint32_t lo = v[1] & 0x3f3f3f3f, hi = (v[2] >> 4 & 0x0f0f0f0f) | (v[1] >> 6 & 0x03030303) << 4;
    const __m128i mn = _mm_set_epi32(0, 0, (int)hi, (int)lo);
    return _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mn, mn)), _mm256_loadu_si256((const __m256i*)bsums));
}
#endif

// 256 elements, 8 groups of 32: x = d * sc * q - dmin * mn
// group c uses qs[32(c/2) .. +31], low nibbles for even c, high nibbles for odd c
struct Q4_K {
    using B = blk_q4_K;
    static constexpr Type id = T_Q4_K;
    static constexpr int QK = 256, G = 32;
    static constexpr bool kInt = true, kSigned = false, kMin = true;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++) {
            b->d = to_f16(r.range(6e-5f, 1.2e-4f));
            b->dmin = to_f16(r.range(4e-4f, 1e-3f));
        }
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float* m) {
        const B& b = blk(row, k);
        int c = k % QK / 32, sc, mn;
        const uint8_t* p = b.qs + 32 * (c / 2);
        for (int l = 0; l < 32; l++)
            q[l] = (int8_t)(c & 1 ? p[l] >> 4 : p[l] & 15);
        scale_min_k4(b.scales, c, sc, mn);
        for (int l = 0; l < 8; l++) {
            s[l] = f16(b.d) * sc;
            m[l] = -f16(b.dmin) * mn;
        }
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128* m) {
        const B& b = blk(row, k);
        int c = k % QK / 32, sc, mn;
        const uint8_t* p = b.qs + 32 * (c / 2);
        const __m128i sh = _mm_cvtsi32_si128(4 * (c & 1)), m15 = _mm_set1_epi8(15);
        q[0] = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)p), sh), m15);
        q[1] = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(p + 16)), sh), m15);
        scale_min_k4(b.scales, c, sc, mn);
        s[0] = s[1] = _mm_set1_ps(f16(b.d) * sc);
        m[0] = m[1] = _mm_set1_ps(-f16(b.dmin) * mn);
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256& m) {
        const B& b = blk(row, k);
        int c = k % QK / 32, sc, mn;
        __m256i x = _mm256_loadu_si256((const __m256i*)(b.qs + 32 * (c / 2)));
        q = _mm256_and_si256(_mm256_srl_epi16(x, _mm_cvtsi32_si128(4 * (c & 1))), _mm256_set1_epi8(15));
        scale_min_k4(b.scales, c, sc, mn);
        s = _mm256_set1_ps(f16(b.d) * sc);
        m = _mm256_set1_ps(-f16(b.dmin) * mn);
    }

    // gemm.h mk_i8b (AVX2): q (unsigned, so no signs) and its group's scale in every int16 lane; the mins' term per
    // block, their dot with the activations' group sums (Q8_K bsums, two per group), times dmsb
    static FB_INLINE float dsb(const B& b) { return f16(b.d); }
    static FB_INLINE float dmsb(const B& b) { return -f16(b.dmin); }
    static FB_INLINE void dec256u(const B& b, int c, __m256i& u, __m256i&, __m256i& sc) {
        int s, mn;
        u = _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)(b.qs + 32 * (c / 2))), _mm_cvtsi32_si128(4 * (c & 1))),
                             _mm256_set1_epi8(15));
        scale_min_k4(b.scales, c, s, mn);
        sc = _mm256_set1_epi16((short)s);
    }
    static FB_INLINE __m256i min256(const B& b, const int16_t* bsums) { return min256_k4(b.scales, bsums); }
#endif
};

}
