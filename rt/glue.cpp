// rt/glue.h, once per ISA: baseline (SSE2) and AVX2 (+FMA, F16C), selected by the compiler flags of this TU
#ifdef __AVX2__
#define FB_ISA FB_AVX2
#define FB_NS glue_avx2_ns
#define GLUE_FN glue_avx2
#else
#define FB_ISA FB_SCALAR
#define FB_NS glue_base_ns
#define GLUE_FN glue_base
#endif
#include "glue.h"
#include "../src/formats/q8_k.h"
#include <cmath>
#include <emmintrin.h>

namespace FB_NS {

// no std templates here: their COMDAT copies could replace the baseline ones at link time
FB_INLINE int lo_(int a, int b) {
    return a < b ? a : b;
}
constexpr int B = 64;   // the scans test a block of 64 against the threshold, and look inside only when it passes

#ifdef __AVX2__
FB_INLINE float hmax(__m256 a) {
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps(h, h, 1)));
}

// the maximum of a block of B floats
FB_INLINE float bmax(const float* x) {
    __m256 a = _mm256_max_ps(_mm256_loadu_ps(x), _mm256_loadu_ps(x + 8)),
           b = _mm256_max_ps(_mm256_loadu_ps(x + 16), _mm256_loadu_ps(x + 24));
    __m256 c = _mm256_max_ps(_mm256_loadu_ps(x + 32), _mm256_loadu_ps(x + 40)),
           d = _mm256_max_ps(_mm256_loadu_ps(x + 48), _mm256_loadu_ps(x + 56));
    return hmax(_mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d)));
}

// exp for x in about [-87, 88] (Cephes polynomial, ~1 ulp)
FB_INLINE __m256 vexp(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
    static const float P[5] = { 1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f };
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    for (int i = 0; i < 5; i++)
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(P[i]));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}
#else
// the maximum of a block of B floats
FB_INLINE float bmax(const float* x) {
    __m128 a = _mm_loadu_ps(x), b = _mm_loadu_ps(x + 4), c = _mm_loadu_ps(x + 8), d = _mm_loadu_ps(x + 12);
    for (int i = 16; i < B; i += 16) {
        a = _mm_max_ps(a, _mm_loadu_ps(x + i));
        b = _mm_max_ps(b, _mm_loadu_ps(x + i + 4));
        c = _mm_max_ps(c, _mm_loadu_ps(x + i + 8));
        d = _mm_max_ps(d, _mm_loadu_ps(x + i + 12));
    }

    a = _mm_max_ps(_mm_max_ps(a, b), _mm_max_ps(c, d));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(a, _mm_shuffle_ps(a, a, 1)));
}
#endif

// the first index of the maximum
int argmax(const float* x, int n) {
    float best = -INFINITY;
    int bi = 0, i = 0;
    for (; i + B <= n; i += B) {
        const float m = bmax(x + i);
        if (m > best) {   // the block's first maximum
            best = m;
            for (int k = i;; k++) {
                if (x[k] == m) {
                    bi = k;
                    break;
                }
            }
        }
    }

    for (; i < n; i++) {
        if (x[i] > best) {
            best = x[i];
            bi = i;
        }
    }

    return bi;
}

float vmax(const float* x, int n) {
    float best = -INFINITY;
    int i = 0;
    for (; i + B <= n; i += B)
        best = fmaxf(best, bmax(x + i));
    for (; i < n; i++)
        best = fmaxf(best, x[i]);
    return best;
}

int above(const float* x, int n, float thr, int* idx, int cap) {
    int c = 0;
    for (int i = 0; i < n; i += B) {
        const int e = lo_(n, i + B);
        if (e - i == B && bmax(x + i) < thr)
            continue;

        for (int k = i; k < e; k++) {
            if (x[k] >= thr) {
                if (c < cap)
                    idx[c] = k;
                c++;
            }
        }
    }

    return c;
}

int topk(const float* x, int n, int k, int* idx) {
    int c = 0;
    auto put = [&](int i) {   // insertion into the sorted list, best first; ties keep the lower index first
        if (c == k && x[i] <= x[idx[c - 1]])
            return;

        int p = c < k ? c++ : c - 1;
        for (; p > 0 && x[idx[p - 1]] < x[i]; p--)
            idx[p] = idx[p - 1];
        idx[p] = i;
    };

    for (int i = 0; i < n; i += B) {
        const int e = lo_(n, i + B);
        if (c == k && e - i == B && bmax(x + i) <= x[idx[k - 1]])
            continue;

        for (int j = i; j < e; j++)
            put(j);
    }

    return c;
}

void silu_mul(const float* g, const float* u, float* h, int n) {
    int i = 0;
#ifdef __AVX2__
    const __m256 one = _mm256_set1_ps(1.0f), sm = _mm256_set1_ps(-0.0f);
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(g + i);
        const __m256 s = _mm256_div_ps(v, _mm256_add_ps(one, vexp(_mm256_xor_ps(v, sm))));
        _mm256_storeu_ps(h + i, _mm256_mul_ps(s, _mm256_loadu_ps(u + i)));
    }
#endif
    for (; i < n; i++)
        h[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}

void relu2_tanh(const float* x, float* h, int n, float clamp) {
    int i = 0;
#ifdef __AVX2__
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    const __m256 vc = _mm256_set1_ps(clamp), scale = _mm256_set1_ps(-2.0f / clamp);
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 pos = _mm256_cmp_ps(v, zero, _CMP_GT_OQ);
        if (!_mm256_movemask_ps(pos)) {
            _mm256_storeu_ps(h + i, zero);
            continue;
        }
        const __m256 e = vexp(_mm256_mul_ps(v, scale));
        const __m256 r = _mm256_mul_ps(vc, _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e)));
        _mm256_storeu_ps(h + i, _mm256_and_ps(pos, _mm256_mul_ps(r, r)));
    }
#endif
    for (; i < n; i++) {
        const float v = x[i];
        if (v <= 0.f) {
            h[i] = 0.f;
        } else {
            const float r = clamp * tanhf(v / clamp);
            h[i] = r * r;
        }
    }
}

void axpy(float* y, const float* x, float a, int n) {
    int i = 0;
#ifdef __AVX2__
    const __m256 va = _mm256_set1_ps(a);
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
#endif
    for (; i < n; i++)
        y[i] += a * x[i];
}

#ifndef __AVX2__
// SSE2 (any x86-64), the AVX2 quantizers 4 lanes wide: cvtps2dq rounds half to even like nearest(), the saturating
// packs clamp at 127
FB_INLINE __m128i q16(const float* x, __m128 m) {
    const __m128i a = _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x), m)), _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + 4), m)));
    const __m128i b =
        _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + 8), m)), _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + 12), m)));
    return _mm_packs_epi16(a, b);
}

FB_INLINE float hmax4(__m128 a) {
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(a, _mm_shuffle_ps(a, a, 1)));
}

FB_INLINE float hmin4(__m128 a) {
    a = _mm_min_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_min_ss(a, _mm_shuffle_ps(a, a, 1)));
}

void quant_k(const float* x, uint8_t* dst, int n) {
    for (blk_q8_K* b = (blk_q8_K*)dst; b < (blk_q8_K*)dst + n / 256; b++, x += 256) {
        __m128 vmax = _mm_set1_ps(-INFINITY), vmin = _mm_set1_ps(INFINITY);
        for (int j = 0; j < 256; j += 4) {
            const __m128 v = _mm_loadu_ps(x + j);
            vmax = _mm_max_ps(vmax, v);
            vmin = _mm_min_ps(vmin, v);
        }

        const float mx = hmax4(vmax), mn = hmin4(vmin), m = -mn > mx ? mn : mx;
        if (m == 0) {
            memset(b, 0, sizeof *b);
            continue;
        }

        const float is = -127 / m;
        const __m128 vs = _mm_set1_ps(is);
        for (int j = 0; j < 16; j++) {   // the sums of 16: psadbw of the bytes biased to unsigned
            const __m128i q = q16(x + 16 * j, vs), s = _mm_sad_epu8(_mm_xor_si128(q, _mm_set1_epi8(-128)), _mm_setzero_si128());
            _mm_storeu_si128((__m128i*)(b->qs + 16 * j), q);
            b->bsums[j] = (int16_t)(_mm_cvtsi128_si32(s) + _mm_cvtsi128_si32(_mm_srli_si128(s, 8)) - 16 * 128);
        }

        b->d = 1 / is;
    }
}

void quant_0(const float* x, uint8_t* dst, int n) {
    const __m128 sm = _mm_set1_ps(-0.0f);
    for (blk_q8_0* b = (blk_q8_0*)dst; b < (blk_q8_0*)dst + n / 32; b++, x += 32) {
        __m128 a = _mm_setzero_ps();
        for (int j = 0; j < 32; j += 4)
            a = _mm_max_ps(a, _mm_andnot_ps(sm, _mm_loadu_ps(x + j)));
        const float d = hmax4(a) / 127, id = d ? 1 / d : 0;
        b->d = to_f16(d);
        _mm_storeu_si128((__m128i*)b->qs, q16(x, _mm_set1_ps(id)));
        _mm_storeu_si128((__m128i*)(b->qs + 16), q16(x + 16, _mm_set1_ps(id)));
    }
}
#endif

void quant(int t, const float* x, uint8_t* d, int n) {
#ifdef __AVX2__
    if (t == T_Q8_K)
        Q8_K::quant256(x, d, n);
    else
        Q8_0::quant256(x, d, n);
#else
    if (t == T_Q8_K)
        quant_k(x, d, n);
    else
        quant_0(x, d, n);
#endif
}

void to_half(const float* x, uint16_t* d, int n, bool bf) {
    int i = 0;
#ifdef __AVX2__
    if (!bf) {
        for (; i + 8 <= n; i += 8)
            _mm_storeu_si128((__m128i*)(d + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
    }
#endif
    for (; i < n; i++)
        d[i] = bf ? to_bf16(x[i]) : to_f16(x[i]);
}

void from_half(const uint16_t* x, float* d, int n, bool bf) {
    int i = 0;
#ifdef __AVX2__
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i*)(x + i));
        _mm256_storeu_ps(d + i, bf ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16)) : _mm256_cvtph_ps(h));
    }
#endif
    for (; i < n; i++)
        d[i] = bf ? bf16(x[i]) : f16(x[i]);
}

}   // namespace FB_NS

Glue GLUE_FN() {
    using namespace FB_NS;
#ifdef __AVX2__
    const char* isa = "avx2";
#else
    const char* isa = "baseline";
#endif
    return { isa, argmax, vmax, above, topk, silu_mul, relu2_tanh, axpy, quant, to_half, from_half };
}
