#pragma once
#include "q4_k.h"

namespace fb {

struct blk_q5_K {
    uint16_t d, dmin;     // super-block scale and min scale (f16)
    uint8_t scales[12];   // 8 6-bit (scale, min) pairs
    uint8_t qh[32];       // the quants' fifth bits
    uint8_t qs[128];      // their low 4 bits
};
static_assert(sizeof(blk_q5_K) == 176);

}

namespace FB_NS {

// Q4_K layout plus a fifth bit: element l of group c gets bit c of qh[l]
struct Q5_K {
    using B = blk_q5_K;
    static constexpr Type id = T_Q5_K;
    static constexpr int QK = 256, G = 32;
    static constexpr bool kInt = true, kSigned = false, kMin = true;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++) {
            b->d = to_f16(r.range(3e-5f, 6e-5f));
            b->dmin = to_f16(r.range(4e-4f, 1e-3f));
        }
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float* m) {
        const B& b = blk(row, k);
        int c = k % QK / 32, sc, mn;
        const uint8_t* p = b.qs + 32 * (c / 2);
        for (int l = 0; l < 32; l++)
            q[l] = (int8_t)((c & 1 ? p[l] >> 4 : p[l] & 15) | (b.qh[l] >> c & 1) << 4);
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
        const __m128i sh = _mm_cvtsi32_si128(4 * (c & 1)), shh = _mm_cvtsi32_si128(c), m15 = _mm_set1_epi8(15), one = _mm_set1_epi8(1);
        for (int t = 0; t < 2; t++) {
            __m128i lo = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(p + 16 * t)), sh), m15);
            __m128i hb = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(b.qh + 16 * t)), shh), one);
            q[t] = _mm_or_si128(lo, _mm_slli_epi16(hb, 4));
        }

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
        __m256i lo = _mm256_and_si256(_mm256_srl_epi16(x, _mm_cvtsi32_si128(4 * (c & 1))), _mm256_set1_epi8(15));
        __m256i hb =
            _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)b.qh), _mm_cvtsi32_si128(c)), _mm256_set1_epi8(1));
        q = _mm256_or_si256(lo, _mm256_slli_epi16(hb, 4));
        scale_min_k4(b.scales, c, sc, mn);
        s = _mm256_set1_ps(f16(b.d) * sc);
        m = _mm256_set1_ps(-f16(b.dmin) * mn);
    }

    // gemm.h mk_i8b (AVX2), as Q4_K: q (unsigned) and its group's scale in every int16 lane, the mins per block
    static FB_INLINE float dsb(const B& b) { return f16(b.d); }
    static FB_INLINE float dmsb(const B& b) { return -f16(b.dmin); }
    static FB_INLINE void dec256u(const B& b, int c, __m256i& u, __m256i&, __m256i& sc) {
        int s, mn;
        const __m256i lo = _mm256_and_si256(
            _mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)(b.qs + 32 * (c / 2))), _mm_cvtsi32_si128(4 * (c & 1))), _mm256_set1_epi8(15));
        const __m256i hb =
            _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)b.qh), _mm_cvtsi32_si128(c)), _mm256_set1_epi8(1));
        u = _mm256_or_si256(lo, _mm256_slli_epi16(hb, 4));
        scale_min_k4(b.scales, c, s, mn);
        sc = _mm256_set1_epi16((short)s);
    }
    static FB_INLINE __m256i min256(const B& b, const int16_t* bsums) { return min256_k4(b.scales, bsums); }
#endif
};

}
