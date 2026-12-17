#pragma once
#include "../simd.h"

namespace fb {

struct blk_q6_K {
    uint8_t ql[128];     // the quants' low 4 bits
    uint8_t qh[64];      // their high 2 bits
    int8_t scales[16];   // an int8 scale per 16
    uint16_t d;          // super-block scale (f16)
};
static_assert(sizeof(blk_q6_K) == 210);

}

namespace FB_NS {

// 256 elements, 16 groups of 16 with int8 scales: x = d * sc * (q - 32)
// element e: h = e/128, t = e%128/32, l = e%32 -> low 4 bits from ql[64h + 32(t&1) + l] (low nibble for t<2),
// high 2 bits from qh[32h + l] >> 2t
struct Q6_K {
    using B = blk_q6_K;
    static constexpr Type id = T_Q6_K;
    static constexpr int QK = 256, G = 16;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(1.5e-5f, 3e-5f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int c = k % QK / 32, h = c / 4, t = c % 4;
        const uint8_t* pl = b.ql + 64 * h + 32 * (t & 1);
        for (int l = 0; l < 32; l++)
            q[l] = (int8_t)(((t < 2 ? pl[l] & 15 : pl[l] >> 4) | (b.qh[32 * h + l] >> 2 * t & 3) << 4) - 32);
        for (int l = 0; l < 8; l++)
            s[l] = f16(b.d) * b.scales[2 * c + l / 4];
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int c = k % QK / 32, h = c / 4, t = c % 4;
        const uint8_t* pl = b.ql + 64 * h + 32 * (t & 1);
        const __m128i sl = _mm_cvtsi32_si128(4 * (t >> 1)), sh = _mm_cvtsi32_si128(2 * t);
        const __m128i m15 = _mm_set1_epi8(15), m3 = _mm_set1_epi8(3), o = _mm_set1_epi8(32);
        for (int u = 0; u < 2; u++) {
            __m128i lo = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(pl + 16 * u)), sl), m15);
            __m128i hi = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(b.qh + 32 * h + 16 * u)), sh), m3);
            q[u] = _mm_sub_epi8(_mm_or_si128(lo, _mm_slli_epi16(hi, 4)), o);
        }

        float d = f16(b.d);
        s[0] = _mm_set1_ps(d * b.scales[2 * c]);
        s[1] = _mm_set1_ps(d * b.scales[2 * c + 1]);
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        int c = k % QK / 32, h = c / 4, t = c % 4;
        __m256i lo = _mm256_and_si256(
            _mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)(b.ql + 64 * h + 32 * (t & 1))), _mm_cvtsi32_si128(4 * (t >> 1))),
            _mm256_set1_epi8(15));
        __m256i hi = _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)(b.qh + 32 * h)), _mm_cvtsi32_si128(2 * t)),
                                      _mm256_set1_epi8(3));
        q = _mm256_sub_epi8(_mm256_or_si256(lo, _mm256_slli_epi16(hi, 4)), _mm256_set1_epi8(32));
        float d = f16(b.d);
        s = bcast2(d * b.scales[2 * c], d * b.scales[2 * c + 1]);
    }

    // gemm.h mk_i8b (AVX2): |q - 32| and q - 32 for its signs, the two groups' scales in the two lanes
    static FB_INLINE float dsb(const B& b) { return f16(b.d); }
    static FB_INLINE void dec256u(const B& b, int c, __m256i& u, __m256i& g, __m256i& sc) {
        const int h = c / 4, t = c % 4;
        const __m256i lo = _mm256_and_si256(
            _mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)(b.ql + 64 * h + 32 * (t & 1))), _mm_cvtsi32_si128(4 * (t >> 1))),
            _mm256_set1_epi8(15));
        const __m256i hi = _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)(b.qh + 32 * h)), _mm_cvtsi32_si128(2 * t)),
                                            _mm256_set1_epi8(3));
        g = _mm256_sub_epi8(_mm256_or_si256(lo, _mm256_slli_epi16(hi, 4)), _mm256_set1_epi8(32));
        u = _mm256_abs_epi8(g);
        sc = _mm256_set_m128i(_mm_set1_epi16(b.scales[2 * c + 1]), _mm_set1_epi16(b.scales[2 * c]));
    }
#endif
};

}
