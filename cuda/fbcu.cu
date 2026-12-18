// fb-op CUDA kernels. The decoders follow the scalar dec_ref of src/formats: 32 elements per call as int8
// with scales per 16, so results match the CPU reference up to fp32 summation order.
#include "fbcu.h"
#include "launch.h"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include "../src/formats/iq_grids.h"

#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
static const cudaStream_t cu_default_stream = cudaStreamPerThread;
#else
static const cudaStream_t cu_default_stream = nullptr;
#endif

// same order as fb::Type
enum {
    T_F32,
    T_F16,
    T_BF16,
    T_E4M3,
    T_Q1_0,
    T_Q2_0,
    T_Q4_0,
    T_Q4_1,
    T_Q5_0,
    T_Q5_1,
    T_Q8_0,
    T_Q8_1,
    T_MXFP4,
    T_NVFP4,
    T_Q2_K,
    T_Q3_K,
    T_Q4_K,
    T_Q5_K,
    T_Q6_K,
    T_Q8_K,
    T_TQ1_0,
    T_TQ2_0,
    T_IQ1_S,
    T_IQ1_M,
    T_IQ2_XXS,
    T_IQ2_XS,
    T_IQ2_S,
    T_IQ3_XXS,
    T_IQ3_S,
    T_IQ4_NL,
    T_IQ4_XS
};

// a CUDA call that must succeed
#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        cudaError_t e_ = (x);                                                                                                              \
        if (e_ != cudaSuccess) {                                                                                                           \
            printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);                                                      \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)

// the IQ codebooks, copied from iq_grids.h by cu_init
__device__ __align__(16) uint64_t g_iq2xxs[256], g_iq2xs[512], g_iq2s[1024], g_iq1s[2048];
__device__ __align__(16) uint32_t g_iq3xxs[256], g_iq3s[512];

// ---------------------------------------------------------------------------------------------
// formats: elements and bytes per block, scale group G (16 / 32), span SG of one float scale, has min, and
// IS: the scale is that float times an integer sub-scale per G (K-quants, IQ). Activations get one scale
// per max(SG, 32) (cu_quant), so the GEMM sums whole SG spans as integers.

template <int T> struct Fmt;
#define FMT(T_, QK_, BY_, G_, SG_, MIN_, IS_)                                                                                              \
    template <> struct Fmt<T_> {                                                                                                           \
        static constexpr int QK = QK_, BY = BY_, G = G_, SG = SG_;                                                                         \
        static constexpr bool MIN = MIN_, IS = IS_;                                                                                        \
    };
//  type        QK   BY   G   SG  MIN IS
FMT(T_Q1_0, 128, 18, 32, 128, 0, 0)
FMT(T_Q2_0, 64, 18, 32, 64, 0, 0)
FMT(T_Q4_0, 32, 18, 32, 32, 0, 0)
FMT(T_Q4_1, 32, 20, 32, 32, 1, 0)
FMT(T_Q5_0, 32, 22, 32, 32, 0, 0)
FMT(T_Q5_1, 32, 24, 32, 32, 1, 0)
FMT(T_Q8_0, 32, 34, 32, 32, 0, 0)
FMT(T_MXFP4, 32, 17, 32, 32, 0, 0)
FMT(T_NVFP4, 64, 36, 16, 16, 0, 0)
FMT(T_Q2_K, 256, 84, 16, 256, 1, 1)
FMT(T_Q3_K, 256, 110, 16, 256, 0, 1)
FMT(T_Q4_K, 256, 144, 32, 256, 1, 1)
FMT(T_Q5_K, 256, 176, 32, 256, 1, 1)
FMT(T_Q6_K, 256, 210, 16, 256, 0, 1)
FMT(T_TQ1_0, 256, 54, 32, 256, 0, 0)
FMT(T_TQ2_0, 256, 66, 32, 256, 0, 0)
FMT(T_IQ1_S, 256, 50, 32, 256, 0, 1)
FMT(T_IQ1_M, 256, 56, 16, 256, 0, 1)
FMT(T_IQ2_XXS, 256, 66, 32, 256, 0, 1)
FMT(T_IQ2_XS, 256, 74, 16, 256, 0, 1)
FMT(T_IQ2_S, 256, 82, 16, 256, 0, 1)
FMT(T_IQ3_XXS, 256, 98, 32, 256, 0, 1)
FMT(T_IQ3_S, 256, 110, 32, 256, 0, 1)
FMT(T_IQ4_NL, 32, 18, 32, 32, 0, 0)
FMT(T_IQ4_XS, 256, 136, 32, 256, 0, 1)

// 32 int8 packed 4 per word; element e = s[h] * is[h] * q[e] + m[h], h = e / 16 (is only if Fmt::IS)
struct Q32 {
    uint32_t w[8];
    float s[2], m[2];
    int is[2];
};

// Decoders read staged copies in shared memory. Blocks keep their global alignment mod 16 there (W 16-byte aligned):
// the largest power of 2 dividing BY, so fp16 loads are aligned and ldw loads N words from an address aligned
// to AL bytes (AL < 4: funnel shifts of aligned words).
__device__ __forceinline__ float h2f(const uint8_t* p) {
    return __half2float(__ushort_as_half(*(const unsigned short*)p));
}
template <int N, int AL = 1> __device__ __forceinline__ void ldw(const uint8_t* p, uint32_t* w) {
    if (AL >= 16 && N % 4 == 0) {
        for (int i = 0; i < N / 4; i++) {
            const uint4 v = ((const uint4*)p)[i];
            w[4 * i] = v.x;
            w[4 * i + 1] = v.y;
            w[4 * i + 2] = v.z;
            w[4 * i + 3] = v.w;
        }

        return;
    }

    if (AL >= 8 && N % 2 == 0) {
        for (int i = 0; i < N / 2; i++) {
            const uint2 v = ((const uint2*)p)[i];
            w[2 * i] = v.x;
            w[2 * i + 1] = v.y;
        }

        return;
    }

    const uint32_t* a = (const uint32_t*)(p - ((uintptr_t)p & 3));
    if (AL >= 4) {
        for (int i = 0; i < N; i++)
            w[i] = a[i];
        return;
    }

    const uint32_t sh = ((uintptr_t)p & 3) * 8;
    uint32_t lo = a[0];
    for (int i = 0; i < N; i++) {
        const uint32_t hi = a[i + 1];
        w[i] = __funnelshift_r(lo, hi, sh);
        lo = hi;
    }
}

// bytes x - c without borrows (needs x + 0x80 - c < 0x100)
__device__ __forceinline__ uint32_t bsub(uint32_t x, uint32_t c) {
    return (x + (0x80 - c) * 0x01010101u) ^ 0x80808080u;
}
// low 4 bits of n -> bytes 0 / 1
__device__ __forceinline__ uint32_t spread4(uint32_t n) {
    return (n & 15) * 0x00204081u & 0x01010101u;
}

// 4 signs (low bits of n) applied to the 4 bytes of x, x bytes > 0
__device__ __forceinline__ uint32_t sgn4(uint32_t x, uint32_t n) {
    const uint32_t s = spread4(n);
    return (x ^ s * 0xff) + s;
}

// o[i] byte j = m[j] byte i
__device__ __forceinline__ void transpose4(const uint32_t* m, uint32_t* o) {
    const uint32_t t0 = __byte_perm(m[0], m[1], 0x5140), t1 = __byte_perm(m[2], m[3], 0x5140);
    const uint32_t t2 = __byte_perm(m[0], m[1], 0x7362), t3 = __byte_perm(m[2], m[3], 0x7362);
    o[0] = __byte_perm(t0, t1, 0x5410);
    o[1] = __byte_perm(t0, t1, 0x7632);
    o[2] = __byte_perm(t2, t3, 0x5410);
    o[3] = __byte_perm(t2, t3, 0x7632);
}

// 16-entry int8 table t (4 words) applied to 4 nibble values held in the bytes of n
__device__ __forceinline__ uint32_t lut16(uint32_t n, const uint32_t* t) {
    const uint32_t s = (n & 7) | (n >> 4 & 0x70) | (n >> 8 & 0x700) | (n >> 12 & 0x7000);
    const uint32_t lo = __byte_perm(t[0], t[1], s), hi = __byte_perm(t[2], t[3], s), m = (n >> 3 & 0x01010101) * 0xff;
    return (lo & ~m) | (hi & m);
}
#define B4(a, b, c, d) ((uint32_t)(uint8_t)(a) | (uint32_t)(uint8_t)(b) << 8 | (uint32_t)(uint8_t)(c) << 16 | (uint32_t)(uint8_t)(d) << 24)
__constant__ uint32_t c_iq4nl[4] = { B4(-127, -104, -83, -65), B4(-49, -35, -22, -10), B4(1, 13, 25, 38), B4(53, 69, 89, 113) };
__constant__ uint32_t c_fp4[4] = { B4(0, 1, 2, 3), B4(4, 6, 8, 12), B4(0, -1, -2, -3), B4(-4, -6, -8, -12) };

// 16 bytes of nibbles (Q4_0 layout: word i -> elements 4i.. low, 16 + 4i.. high) through a table
__device__ __forceinline__ void nib4(Q32& r, const uint32_t* x, const uint32_t* lut) {
    const uint32_t t[4] = { lut[0], lut[1], lut[2], lut[3] };
    for (int i = 0; i < 4; i++) {
        r.w[i] = lut16(x[i] & 0x0f0f0f0f, t);
        r.w[4 + i] = lut16(x[i] >> 4 & 0x0f0f0f0f, t);
    }
}

// 5-bit: nibbles from x, bit 4 from qh (elements 0..31)
__device__ __forceinline__ void nib5(Q32& r, uint32_t qh, const uint32_t* x) {
    for (int i = 0; i < 4; i++) {
        r.w[i] = (x[i] & 0x0f0f0f0f) | spread4(qh >> 4 * i) << 4;
        r.w[4 + i] = (x[i] >> 4 & 0x0f0f0f0f) | spread4(qh >> (16 + 4 * i)) << 4;
    }
}

__device__ __forceinline__ void scale(Q32& r, float s) {
    r.s[0] = r.s[1] = s;
}
__device__ __forceinline__ uint32_t sign7(uint32_t i) {
    return i | (__popc(i) & 1) << 7;
}   // 7 sign bits + parity

__device__ __forceinline__ void scale_min_k4(const uint8_t* q, int j, int& sc, int& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 15) | (q[j - 4] >> 6) << 4;
        mn = (q[j + 4] >> 4) | (q[j] >> 6) << 4;
    }
}

__device__ __forceinline__ float ue4m3_half(uint32_t x) {
    if (x == 0x7f)
        return 0.0f;

    const uint32_t e = x >> 3 & 15, m = x & 7;
    return e ? __uint_as_float((e + 119) << 23 | m << 20) : (float)m * 0.0009765625f;
}

// trits per byte: ((x * 3^p) & 255) * 3 >> 8, on 4 bytes
__device__ __forceinline__ uint32_t trit4(uint32_t x, uint32_t p) {
    const uint32_t e = ((x & 0x00ff00ff) * p & 0x00ff00ff) * 3, o = ((x >> 8 & 0x00ff00ff) * p & 0x00ff00ff) * 3;
    return (e >> 8 & 0x00030003) | (o & 0x03000300);
}

// iq1 grid bytes are -1..1: 8 g + ds per byte, biased to 0x80 so ds = +-1 (dsw = +-0x01010101) never carries
__device__ __forceinline__ uint32_t iq1w(uint32_t g, uint32_t dsw) {
    return (((g << 3 & 0xf8f8f8f8) ^ 0x80808080) + dsw) ^ 0x80808080;
}

// b: block, c: 32-element chunk within the block
template <int T> __device__ __forceinline__ void dec(const uint8_t* b, int c, Q32& r);

template <> __device__ __forceinline__ void dec<T_Q1_0>(const uint8_t* b, int c, Q32& r) {
    uint32_t x;
    ldw<1>(b + 2 + 4 * c, &x);
    for (int i = 0; i < 8; i++)   // bit -> +1 / -1
        r.w[i] = ~(spread4(x >> 4 * i) * 0xfe);
    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_Q2_0>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[2];
    ldw<2>(b + 2 + 8 * c, x);
    for (int h = 0; h < 2; h++) {   // byte i of x[h]: elements 16h + 4i + j at bits 2j
        uint32_t m[4];
        for (int j = 0; j < 4; j++)
            m[j] = bsub(x[h] >> 2 * j & 0x03030303, 1);
        transpose4(m, r.w + 4 * h);
    }

    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_Q4_0>(const uint8_t* b, int, Q32& r) {
    uint32_t x[4];
    ldw<4>(b + 2, x);
    for (int i = 0; i < 4; i++) {
        r.w[i] = bsub(x[i] & 0x0f0f0f0f, 8);
        r.w[4 + i] = bsub(x[i] >> 4 & 0x0f0f0f0f, 8);
    }

    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_Q4_1>(const uint8_t* b, int, Q32& r) {
    uint32_t x[4];
    ldw<4, 4>(b + 4, x);
    for (int i = 0; i < 4; i++) {
        r.w[i] = x[i] & 0x0f0f0f0f;
        r.w[4 + i] = x[i] >> 4 & 0x0f0f0f0f;
    }

    scale(r, h2f(b));
    r.m[0] = r.m[1] = h2f(b + 2);
}

template <> __device__ __forceinline__ void dec<T_Q5_0>(const uint8_t* b, int, Q32& r) {
    uint32_t x[5];
    ldw<5>(b + 2, x);   // qh, qs
    nib5(r, x[0], x + 1);
    for (int i = 0; i < 8; i++)
        r.w[i] = bsub(r.w[i], 16);
    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_Q5_1>(const uint8_t* b, int, Q32& r) {
    uint32_t x[5];
    ldw<5, 4>(b + 4, x);
    nib5(r, x[0], x + 1);
    scale(r, h2f(b));
    r.m[0] = r.m[1] = h2f(b + 2);
}

template <> __device__ __forceinline__ void dec<T_Q8_0>(const uint8_t* b, int, Q32& r) {
    ldw<8>(b + 2, r.w);
    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_MXFP4>(const uint8_t* b, int, Q32& r) {
    uint32_t x[4];
    ldw<4>(b + 1, x);
    nib4(r, x, c_fp4);
    const uint32_t e = b[0];
    scale(r, __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23));
}

template <> __device__ __forceinline__ void dec<T_NVFP4>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[4];
    ldw<4, 4>(b + 4 + 16 * c, x);
    const uint32_t t[4] = { c_fp4[0], c_fp4[1], c_fp4[2], c_fp4[3] };
    for (int h = 0; h < 2; h++) {   // per 16: byte j low nibble -> element j, high -> 8 + j
        r.w[4 * h] = lut16(x[2 * h] & 0x0f0f0f0f, t);
        r.w[4 * h + 1] = lut16(x[2 * h + 1] & 0x0f0f0f0f, t);
        r.w[4 * h + 2] = lut16(x[2 * h] >> 4 & 0x0f0f0f0f, t);
        r.w[4 * h + 3] = lut16(x[2 * h + 1] >> 4 & 0x0f0f0f0f, t);
        r.s[h] = ue4m3_half(b[2 * c + h]);
    }
}

template <> __device__ __forceinline__ void dec<T_Q2_K>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[8];
    ldw<8, 4>(b + 16 + 32 * (c / 4), x);
    for (int i = 0; i < 8; i++)
        r.w[i] = x[i] >> 2 * (c % 4) & 0x03030303;
    const float dm = h2f(b + 82);
    for (int t = 0; t < 2; t++) {
        const int sc = b[2 * c + t];
        r.is[t] = sc & 15;
        r.m[t] = -dm * (float)(sc >> 4);
    }

    scale(r, h2f(b + 80));
}

template <> __device__ __forceinline__ void dec<T_Q3_K>(const uint8_t* b, int c, Q32& r) {
    const int h = c / 4, j = c % 4;
    uint32_t x[8], hm[8];
    ldw<8>(b + 32 + 32 * h, x);
    ldw<8>(b, hm);
    for (int i = 0; i < 8; i++)
        r.w[i] = bsub((x[i] >> 2 * j & 0x03030303) | (hm[i] >> (4 * h + j) & 0x01010101) << 2, 4);
    const uint8_t* sc = b + 96;
    for (int t = 0; t < 2; t++) {
        const int i = 2 * c + t, lo = i < 8 ? sc[i] & 15 : sc[i - 8] >> 4, hi = sc[8 + i % 4] >> 2 * (i / 4) & 3;
        r.is[t] = (lo | hi << 4) - 32;
    }

    scale(r, h2f(b + 108));
}

template <> __device__ __forceinline__ void dec<T_Q4_K>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[8];
    ldw<8, 16>(b + 16 + 32 * (c / 2), x);
    for (int i = 0; i < 8; i++)
        r.w[i] = x[i] >> 4 * (c & 1) & 0x0f0f0f0f;
    int sc, mn;
    scale_min_k4(b + 4, c, sc, mn);
    scale(r, h2f(b));
    r.is[0] = r.is[1] = sc;
    r.m[0] = r.m[1] = -h2f(b + 2) * (float)mn;
}

template <> __device__ __forceinline__ void dec<T_Q5_K>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[8], qh[8];
    ldw<8, 16>(b + 48 + 32 * (c / 2), x);
    ldw<8, 16>(b + 16, qh);
    for (int i = 0; i < 8; i++)
        r.w[i] = (x[i] >> 4 * (c & 1) & 0x0f0f0f0f) | (qh[i] >> c & 0x01010101) << 4;
    int sc, mn;
    scale_min_k4(b + 4, c, sc, mn);
    scale(r, h2f(b));
    r.is[0] = r.is[1] = sc;
    r.m[0] = r.m[1] = -h2f(b + 2) * (float)mn;
}

template <> __device__ __forceinline__ void dec<T_Q6_K>(const uint8_t* b, int c, Q32& r) {
    const int h = c / 4, t = c % 4;
    uint32_t pl[8], qh[8];
    ldw<8>(b + 64 * h + 32 * (t & 1), pl);
    ldw<8>(b + 128 + 32 * h, qh);
    for (int i = 0; i < 8; i++)
        r.w[i] = bsub((pl[i] >> 4 * (t >> 1) & 0x0f0f0f0f) | (qh[i] >> 2 * t & 0x03030303) << 4, 32);
    for (int u = 0; u < 2; u++)
        r.is[u] = (int8_t)b[192 + 2 * c + u];
    scale(r, h2f(b + 208));
}

// 5 trits per byte in b[0..31] (elements 0..159, 32 per power of 3) and b[32..47] (160..239, 16 per power),
// 4 per byte in b[48..51] (240..255, 4 per power)
template <> __device__ __forceinline__ void dec<T_TQ1_0>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[8];
    ldw<8>(b + (c < 5 ? 0 : 32), x);
    for (int i = 0; i < 8; i++) {
        const int hw = 2 * (c - 5) + i / 4, p = c < 5 ? c : hw < 5 ? hw : i - 4;
        const uint32_t v = c < 5 ? x[i] : hw < 5 ? x[i & 3] : x[4];
        r.w[i] = bsub(trit4(v, (uint32_t)(0xf3511b090301ull >> 8 * p) & 255), 1);
    }

    scale(r, h2f(b + 52));
}

template <> __device__ __forceinline__ void dec<T_TQ2_0>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[8];
    ldw<8>(b + 32 * (c / 4), x);
    for (int i = 0; i < 8; i++)
        r.w[i] = bsub(x[i] >> 2 * (c % 4) & 0x03030303, 1);
    scale(r, h2f(b + 64));
}

template <> __device__ __forceinline__ void dec<T_IQ1_S>(const uint8_t* b, int c, Q32& r) {
    uint32_t qs;
    ldw<1>(b + 2 + 4 * c, &qs);
    const uint32_t qh = *(const uint16_t*)(b + 34 + 2 * c), dsw = qh & 0x8000 ? 0xfefefeffu : 0x01010101u;
    for (int l = 0; l < 4; l++) {
        const uint64_t g = g_iq1s[(qs >> 8 * l & 255) | (qh >> 3 * l & 7) << 8];
        r.w[2 * l] = iq1w((uint32_t)g, dsw);
        r.w[2 * l + 1] = iq1w((uint32_t)(g >> 32), dsw);
    }

    scale(r, h2f(b) * 0.125f);
    r.is[0] = r.is[1] = 2 * (qh >> 12 & 7) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ1_M>(const uint8_t* b, int c, Q32& r) {
    uint32_t qs, sc[2];
    ldw<1, 4>(b + 4 * c, &qs);
    ldw<2, 8>(b + 48, sc);
    const uint32_t qb = *(const uint16_t*)(b + 32 + 2 * c);
    for (int l = 0; l < 4; l++) {
        const uint32_t q = qb >> 4 * l;   // 3 bits grid index high, bit 3: delta sign
        const uint64_t g = g_iq1s[(qs >> 8 * l & 255) | (q & 7) << 8];
        const uint32_t dsw = q & 8 ? 0xfefefeffu : 0x01010101u;
        r.w[2 * l] = iq1w((uint32_t)g, dsw);
        r.w[2 * l + 1] = iq1w((uint32_t)(g >> 32), dsw);
    }

    const uint32_t dh = (sc[0] >> 12 & 0xf) | (sc[0] >> 24 & 0xf0) | (sc[1] >> 4 & 0xf00) | (sc[1] >> 16 & 0xf000);
    const uint32_t v = (c < 4 ? sc[0] : sc[1]) >> 16 * (c >> 1 & 1) >> 6 * (c & 1);
    scale(r, __half2float(__ushort_as_half((unsigned short)dh)) * 0.125f);
    r.is[0] = 2 * (v & 7) + 1;
    r.is[1] = 2 * (v >> 3 & 7) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ2_XXS>(const uint8_t* b, int c, Q32& r) {
    uint32_t a[2];
    ldw<2>(b + 2 + 8 * c, a);
    for (int l = 0; l < 4; l++) {
        const uint64_t g = g_iq2xxs[a[0] >> 8 * l & 255];
        const uint32_t sg = sign7(a[1] >> 7 * l & 127);
        r.w[2 * l] = sgn4((uint32_t)g, sg);
        r.w[2 * l + 1] = sgn4((uint32_t)(g >> 32), sg >> 4);
    }

    scale(r, h2f(b) * 0.125f);
    r.is[0] = r.is[1] = 2 * (a[1] >> 28) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ2_XS>(const uint8_t* b, int c, Q32& r) {
    uint32_t a[2];
    ldw<2>(b + 2 + 8 * c, a);
    for (int l = 0; l < 4; l++) {
        const uint32_t v = a[l / 2] >> 16 * (l & 1), sg = sign7(v >> 9 & 127);
        const uint64_t g = g_iq2xs[v & 511];
        r.w[2 * l] = sgn4((uint32_t)g, sg);
        r.w[2 * l + 1] = sgn4((uint32_t)(g >> 32), sg >> 4);
    }

    const uint32_t sc = b[66 + c];
    scale(r, h2f(b) * 0.125f);
    r.is[0] = 2 * (sc & 15) + 1;
    r.is[1] = 2 * (sc >> 4) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ2_S>(const uint8_t* b, int c, Q32& r) {
    uint32_t qs, sg;
    ldw<1>(b + 2 + 4 * c, &qs);
    ldw<1>(b + 34 + 4 * c, &sg);
    const uint32_t qh = b[66 + c];
    for (int l = 0; l < 4; l++) {
        const uint64_t g = g_iq2s[(qs >> 8 * l & 255) | (qh << (8 - 2 * l) & 0x300)];
        r.w[2 * l] = sgn4((uint32_t)g, sg >> 8 * l);
        r.w[2 * l + 1] = sgn4((uint32_t)(g >> 32), sg >> (8 * l + 4));
    }

    const uint32_t sc = b[74 + c];
    scale(r, h2f(b) * 0.125f);
    r.is[0] = 2 * (sc & 15) + 1;
    r.is[1] = 2 * (sc >> 4) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ3_XXS>(const uint8_t* b, int c, Q32& r) {
    uint32_t q[2], a;
    ldw<2>(b + 2 + 8 * c, q);
    ldw<1>(b + 66 + 4 * c, &a);
    for (int l = 0; l < 4; l++) {
        const uint32_t i = q[l / 2] >> 16 * (l & 1), sg = sign7(a >> 7 * l & 127);
        r.w[2 * l] = sgn4(g_iq3xxs[i & 255], sg);
        r.w[2 * l + 1] = sgn4(g_iq3xxs[i >> 8 & 255], sg >> 4);
    }

    scale(r, h2f(b) * 0.25f);
    r.is[0] = r.is[1] = 2 * (a >> 28) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ3_S>(const uint8_t* b, int c, Q32& r) {
    uint32_t q[2], sg;
    ldw<2>(b + 2 + 8 * c, q);
    ldw<1>(b + 74 + 4 * c, &sg);
    const uint32_t qh = b[66 + c];
    for (int l = 0; l < 4; l++) {
        const uint32_t i = q[l / 2] >> 16 * (l & 1);
        r.w[2 * l] = sgn4(g_iq3s[(i & 255) | (qh >> 2 * l & 1) << 8], sg >> 8 * l);
        r.w[2 * l + 1] = sgn4(g_iq3s[(i >> 8 & 255) | (qh >> (2 * l + 1) & 1) << 8], sg >> (8 * l + 4));
    }

    scale(r, h2f(b));
    r.is[0] = r.is[1] = 1 + 2 * (b[106 + c / 2] >> 4 * (c & 1) & 15);
}

template <> __device__ __forceinline__ void dec<T_IQ4_NL>(const uint8_t* b, int, Q32& r) {
    uint32_t x[4];
    ldw<4>(b + 2, x);
    nib4(r, x, c_iq4nl);
    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_IQ4_XS>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[4];
    ldw<4, 8>(b + 8 + 16 * c, x);
    nib4(r, x, c_iq4nl);
    const int ls = (b[4 + c / 2] >> 4 * (c % 2) & 15) | (*(const uint16_t*)(b + 2) >> 2 * c & 3) << 4;
    scale(r, h2f(b));
    r.is[0] = r.is[1] = ls - 32;
}

template <int T> __device__ __forceinline__ Q32 dec_at(const uint8_t* row, int k) {
    Q32 r = {};
    dec<T>(row + (size_t)(k / Fmt<T>::QK) * Fmt<T>::BY, k % Fmt<T>::QK / 32, r);
    return r;
}

// ---------------------------------------------------------------------------------------------
// activations: int8 with scale amax / 127 per AQ elements (stored per 32), plus scale * sum per MG (formats with mins)

// cu_quant's order for k_few: lane t of an MMA (4 of its 16 elements of K) reads 16 bytes of each 64 elements, its 4 in each
// 16. The sums of every 16 as 64 hi + lo in two bytes, a block's 16 hi then its 16 lo
__device__ __forceinline__ int few_pos(int i) {
    return (i & ~63) + i % 16 / 4 * 16 + i % 64 / 16 * 4 + i % 4;
}

template <int AQ, int MG, bool FEW = false> __global__ void __launch_bounds__(256) k_quant(const float* __restrict__ A, CuAct a) {
    __shared__ float wmax[8];
    const int i = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float x = A[i];
    float amax = fabsf(x);
    for (int o = 16; o; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    if (AQ > 32) {
        if (lane == 0)
            wmax[w] = amax;
        __syncthreads();
        for (int j = 0; j < AQ / 32; j++)
            amax = fmaxf(amax, wmax[(w & ~(AQ / 32 - 1)) + j]);
    }

    const float s = amax / 127.0f;
    const int q = s > 0 ? __float2int_rn(x / s) : 0;
    a.q[FEW ? few_pos(i) : i] = (int8_t)q;
    if (lane == 0)
        a.s[i / 32] = s;
    if (MG) {
        int sum = q;
        for (int o = MG / 2; o; o >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, o);
        if ((lane & (MG - 1)) == 0) {
            if (FEW) {
                int8_t* m = (int8_t*)a.m + i / 256 * 32 + i % 256 / 16;
                m[0] = (int8_t)(sum >> 6);
                m[16] = (int8_t)(sum & 63);
            } else {
                a.m[i / (MG ? MG : 1)] = s * (float)sum;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// shared memory: ldmatrix, cp.async

__device__ __forceinline__ uint32_t sptr(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

// four 8x8 b16 matrices; lanes 8j..8j+7 give the row addresses of matrix j
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sptr(p)));
}

// cp.async (sm_80): 16 bytes, or 4 bytes; ok = false zero-fills
__device__ __forceinline__ void cp16(void* d, const void* s, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sptr(d)), "l"(s), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ void cp4(void* d, const void* s, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sptr(d)), "l"(s), "r"(ok ? 4 : 0));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;");
}
template <int N = 0> __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// ---------------------------------------------------------------------------------------------
// GEMV (few rows, weight streaming): one warp per output column. Per step the warp copies the next 32 chunks
// (1024 elements) of its row into shared memory with coalesced 16-byte loads, then lane l decodes chunk l.
// (Double buffering with cp.async measured slower: on power-capped GPUs energy per byte, not latency, binds.)
// PASS: blockIdx.y passes of MR rows (a template argument: the arithmetic costs 3 - 4 rows 10% on the 3090)

template <int T, int MR, bool PASS = false> __global__ void __launch_bounds__(128)
    k_gemv(const uint8_t* __restrict__ W, size_t ldw, CuAct a, float* __restrict__ C, int M, int N, int K) {
    using F = Fmt<T>;
    const int m0 = PASS ? blockIdx.y * MR : 0;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;   // bytes per step, 16-byte copies with lead
    __shared__ uint4 sbuf[4][NV + 2];                                 // + decoder over-read
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, n = blockIdx.x * 4 + wid, nc = K / 32;
    const uint8_t* src = W + (size_t)n * ldw;
    const int8_t* aq[MR];
    const float *as[MR], *am[MR];
    for (int r = 0; r < MR; r++) {
        const int rr = PASS ? m0 + r : r < M ? r : 0;   // padding rows redo row 0, not stored (PASS: none)
        aq[r] = a.q + (size_t)rr * K + 32 * lane;
        as[r] = a.s + (size_t)rr * nc + lane;
        am[r] = a.m + (size_t)rr * (K / F::G) + 32 / F::G * lane;
    }

    float acc[MR] = {};
    for (int c0 = 0; c0 < nc; c0 += 32, src += SEG) {
        const int nch = min(32, nc - c0), lead = (int)((uintptr_t)src & 15), nv = (F::BY * nch * 32 / F::QK + lead + 15) / 16;
        const uint4* s16 = (const uint4*)(src - lead);
        for (int j = 0; j < (NV + 31) / 32; j++)
            if (lane + 32 * j < nv)
                sbuf[wid][lane + 32 * j] = __ldg(s16 + lane + 32 * j);
        __syncwarp();
        if (lane < nch) {
            const Q32 q = dec_at<T>((const uint8_t*)sbuf[wid] + lead, 32 * lane);
            for (int r = 0; r < MR; r++) {
                const int4* ap = (const int4*)(aq[r] + 32 * c0);
                const int4 x0 = ap[0], x1 = ap[1];
                int d0 = __dp4a((int)q.w[0], x0.x, 0), d1 = __dp4a((int)q.w[4], x1.x, 0);
                d0 = __dp4a((int)q.w[1], x0.y, d0);
                d1 = __dp4a((int)q.w[5], x1.y, d1);
                d0 = __dp4a((int)q.w[2], x0.z, d0);
                d1 = __dp4a((int)q.w[6], x1.z, d1);
                d0 = __dp4a((int)q.w[3], x0.w, d0);
                d1 = __dp4a((int)q.w[7], x1.w, d1);
                float v;
                if (F::IS)
                    v = q.s[0] * (float)(F::G == 32 ? q.is[0] * (d0 + d1) : q.is[0] * d0 + q.is[1] * d1);
                else if (F::G == 32)
                    v = q.s[0] * (float)(d0 + d1);
                else
                    v = q.s[0] * (float)d0 + q.s[1] * (float)d1;
                v *= as[r][c0];
                if (F::MIN && F::G == 32)
                    v += q.m[0] * am[r][c0];
                if (F::MIN && F::G == 16)
                    v += q.m[0] * am[r][2 * c0] + q.m[1] * am[r][2 * c0 + 1];
                acc[r] += v;
            }
        }

        __syncwarp();
    }

    for (int r = 0; r < MR; r++) {
        float v = acc[r];
        for (int o = 16; o; o >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0 && (PASS || r < M))
            C[(size_t)(m0 + r) * N + n] = v;
    }
}

// multi-matrix GEMV over shared activations: up to 4 matrices of the same type, K, and ldw in one launch
template <int T, int MR> __global__ void __launch_bounds__(128)
    k_gemv_multi(CuMats ms, size_t ldw, CuAct a, int M, int K) {
    using F = Fmt<T>;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;
    __shared__ uint4 sbuf[4][NV + 2];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nc = K / 32;
    int n = blockIdx.x * 4 + wid, mi = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        if (n < ms.N[i]) {
            mi = i;
            break;
        }
        n -= ms.N[i];
        mi = i + 1;
    }
    if (mi >= 4 || n >= ms.N[mi])
        return;

    const int N = ms.N[mi];
    float* __restrict__ C = ms.C[mi];
    const uint8_t* src = ms.W[mi] + (size_t)n * ldw;
    const int8_t* aq[MR];
    const float *as[MR], *am[MR];
    for (int r = 0; r < MR; r++) {
        const int rr = r < M ? r : 0;
        aq[r] = a.q + (size_t)rr * K + 32 * lane;
        as[r] = a.s + (size_t)rr * nc + lane;
        am[r] = a.m + (size_t)rr * (K / F::G) + 32 / F::G * lane;
    }

    float acc[MR] = {};
    for (int c0 = 0; c0 < nc; c0 += 32, src += SEG) {
        const int nch = min(32, nc - c0), lead = (int)((uintptr_t)src & 15), nv = (F::BY * nch * 32 / F::QK + lead + 15) / 16;
        const uint4* s16 = (const uint4*)(src - lead);
        for (int j = 0; j < (NV + 31) / 32; j++)
            if (lane + 32 * j < nv)
                sbuf[wid][lane + 32 * j] = __ldg(s16 + lane + 32 * j);
        __syncwarp();
        if (lane < nch) {
            const Q32 q = dec_at<T>((const uint8_t*)sbuf[wid] + lead, 32 * lane);
            for (int r = 0; r < MR; r++) {
                const int4* ap = (const int4*)(aq[r] + 32 * c0);
                const int4 x0 = ap[0], x1 = ap[1];
                int d0 = __dp4a((int)q.w[0], x0.x, 0), d1 = __dp4a((int)q.w[4], x1.x, 0);
                d0 = __dp4a((int)q.w[1], x0.y, d0);
                d1 = __dp4a((int)q.w[5], x1.y, d1);
                d0 = __dp4a((int)q.w[2], x0.z, d0);
                d1 = __dp4a((int)q.w[6], x1.z, d1);
                d0 = __dp4a((int)q.w[3], x0.w, d0);
                d1 = __dp4a((int)q.w[7], x1.w, d1);
                float v;
                if (F::IS)
                    v = q.s[0] * (float)(F::G == 32 ? q.is[0] * (d0 + d1) : q.is[0] * d0 + q.is[1] * d1);
                else if (F::G == 32)
                    v = q.s[0] * (float)(d0 + d1);
                else
                    v = q.s[0] * (float)d0 + q.s[1] * (float)d1;
                v *= as[r][c0];
                if (F::MIN && F::G == 32)
                    v += q.m[0] * am[r][c0];
                if (F::MIN && F::G == 16)
                    v += q.m[0] * am[r][2 * c0] + q.m[1] * am[r][2 * c0 + 1];
                acc[r] += v;
            }
        }

        __syncwarp();
    }

    for (int r = 0; r < MR; r++) {
        float v = acc[r];
        for (int o = 16; o; o >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0 && r < M)
            C[(size_t)r * N + n] = v;
    }
}

// grouped GEMV (MoE experts): the k_gemv warp loop for W row n against m <= MR activation rows given by position
// (rows[p] or p itself), output rows p0 .. p0 + m
template <int T, int MR> __device__ __forceinline__ void gemv_rows(const uint8_t* src, uint4* sb, CuAct a, const int* rows, float* C, int N,
                                                                   int K, int n, int p0, int m) {
    using F = Fmt<T>;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;
    const int lane = threadIdx.x & 31, nc = K / 32;
    const int8_t* aq[MR];
    const float *as[MR], *am[MR];
    for (int r = 0; r < MR; r++) {
        const int p = p0 + (r < m ? r : 0), rr = rows ? rows[p] : p;
        aq[r] = a.q + (size_t)rr * K + 32 * lane;
        as[r] = a.s + (size_t)rr * nc + lane;
        am[r] = a.m + (size_t)rr * (K / F::G) + 32 / F::G * lane;
    }

    float acc[MR] = {};
    for (int c0 = 0; c0 < nc; c0 += 32, src += SEG) {
        const int nch = min(32, nc - c0), lead = (int)((uintptr_t)src & 15), nv = (F::BY * nch * 32 / F::QK + lead + 15) / 16;
        const uint4* s16 = (const uint4*)(src - lead);
        for (int j = 0; j < (NV + 31) / 32; j++)
            if (lane + 32 * j < nv)
                sb[lane + 32 * j] = __ldg(s16 + lane + 32 * j);
        __syncwarp();
        if (lane < nch) {
            const Q32 q = dec_at<T>((const uint8_t*)sb + lead, 32 * lane);
            for (int r = 0; r < MR; r++) {
                const int4* ap = (const int4*)(aq[r] + 32 * c0);
                const int4 x0 = ap[0], x1 = ap[1];
                int d0 = __dp4a((int)q.w[0], x0.x, 0), d1 = __dp4a((int)q.w[4], x1.x, 0);
                d0 = __dp4a((int)q.w[1], x0.y, d0);
                d1 = __dp4a((int)q.w[5], x1.y, d1);
                d0 = __dp4a((int)q.w[2], x0.z, d0);
                d1 = __dp4a((int)q.w[6], x1.z, d1);
                d0 = __dp4a((int)q.w[3], x0.w, d0);
                d1 = __dp4a((int)q.w[7], x1.w, d1);
                float v;
                if (F::IS)
                    v = q.s[0] * (float)(F::G == 32 ? q.is[0] * (d0 + d1) : q.is[0] * d0 + q.is[1] * d1);
                else if (F::G == 32)
                    v = q.s[0] * (float)(d0 + d1);
                else
                    v = q.s[0] * (float)d0 + q.s[1] * (float)d1;
                v *= as[r][c0];
                if (F::MIN && F::G == 32)
                    v += q.m[0] * am[r][c0];
                if (F::MIN && F::G == 16)
                    v += q.m[0] * am[r][2 * c0] + q.m[1] * am[r][2 * c0 + 1];
                acc[r] += v;
            }
        }

        __syncwarp();
    }

    for (int r = 0; r < MR; r++) {
        float v = acc[r];
        for (int o = 16; o; o >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0 && r < m)
            C[(size_t)(p0 + r) * N + n] = v;
    }
}

// gemv_rows for RW consecutive W rows n .. n + RW - 1 at once: every row's segment loads are in flight before the
// decode, instead of one row's (decode-sized groups are latency-bound: at K = 640 a row is a single segment)
template <int T, int MR, int RW>
__device__ __forceinline__ void gemv_rows_w(const uint8_t* src, size_t ldw, uint4 (*sb)[(Fmt<T>::BY * 1024 / Fmt<T>::QK + 30) / 16 + 2], CuAct a,
                                            const int* rows, float* C, int N, int K, int n, int p0, int m) {
    using F = Fmt<T>;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;
    const int lane = threadIdx.x & 31, nc = K / 32;
    const int8_t* aq[MR];
    const float *as[MR], *am[MR];
    for (int r = 0; r < MR; r++) {
        const int p = p0 + (r < m ? r : 0), rr = rows ? rows[p] : p;
        aq[r] = a.q + (size_t)rr * K + 32 * lane;
        as[r] = a.s + (size_t)rr * nc + lane;
        am[r] = a.m + (size_t)rr * (K / F::G) + 32 / F::G * lane;
    }

    float acc[RW][MR] = {};
    for (int c0 = 0; c0 < nc; c0 += 32, src += SEG) {
        const int nch = min(32, nc - c0);
        int lead[RW];
#pragma unroll
        for (int i = 0; i < RW; i++) {
            const uint8_t* s = src + i * ldw;
            lead[i] = (int)((uintptr_t)s & 15);
            const int nv = (F::BY * nch * 32 / F::QK + lead[i] + 15) / 16;
            const uint4* s16 = (const uint4*)(s - lead[i]);
            for (int j = 0; j < (NV + 31) / 32; j++)
                if (lane + 32 * j < nv)
                    sb[i][lane + 32 * j] = __ldg(s16 + lane + 32 * j);
        }

        __syncwarp();
        if (lane < nch) {   // the rows decoded first, then each activation row loaded once for all of them
            Q32 qs[RW];
#pragma unroll
            for (int i = 0; i < RW; i++)
                qs[i] = dec_at<T>((const uint8_t*)sb[i] + lead[i], 32 * lane);
            for (int r = 0; r < MR; r++) {
                const int4* ap = (const int4*)(aq[r] + 32 * c0);
                const int4 x0 = ap[0], x1 = ap[1];
#pragma unroll
                for (int i = 0; i < RW; i++) {
                    const Q32& q = qs[i];
                    int d0 = __dp4a((int)q.w[0], x0.x, 0), d1 = __dp4a((int)q.w[4], x1.x, 0);
                    d0 = __dp4a((int)q.w[1], x0.y, d0);
                    d1 = __dp4a((int)q.w[5], x1.y, d1);
                    d0 = __dp4a((int)q.w[2], x0.z, d0);
                    d1 = __dp4a((int)q.w[6], x1.z, d1);
                    d0 = __dp4a((int)q.w[3], x0.w, d0);
                    d1 = __dp4a((int)q.w[7], x1.w, d1);
                    float v;
                    if (F::IS)
                        v = q.s[0] * (float)(F::G == 32 ? q.is[0] * (d0 + d1) : q.is[0] * d0 + q.is[1] * d1);
                    else if (F::G == 32)
                        v = q.s[0] * (float)(d0 + d1);
                    else
                        v = q.s[0] * (float)d0 + q.s[1] * (float)d1;
                    v *= as[r][c0];
                    if (F::MIN && F::G == 32)
                        v += q.m[0] * am[r][c0];
                    if (F::MIN && F::G == 16)
                        v += q.m[0] * am[r][2 * c0] + q.m[1] * am[r][2 * c0 + 1];
                    acc[i][r] += v;
                }
            }
        }

        __syncwarp();
    }

#pragma unroll
    for (int i = 0; i < RW; i++)
        for (int r = 0; r < MR; r++) {
            float v = acc[i][r];
            for (int o = 16; o; o >>= 1)
                v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0 && r < m)
                C[(size_t)(p0 + r) * N + n + i] = v;
        }
}

// RW W rows per warp: groups of up to 2 activation rows take them together (gemv_rows_w), larger ones row by row
template <int T, int RW> __global__ void __launch_bounds__(128)
    k_gemv_g(const uint8_t* __restrict__ W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows,
             CuAct a, float* __restrict__ C, int N, int K) {
    using F = Fmt<T>;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;
    __shared__ uint4 sbuf[4][RW][NV + 2];
    const int g = blockIdx.y;
    if (g >= *ng)
        return;

    const int wid = threadIdx.x >> 5, n0 = (blockIdx.x * 4 + wid) * RW;
    const uint8_t* src0 = W + (size_t)gslot[g] * wstride + (size_t)n0 * ldw;
    for (int p = off[g], e = off[g + 1]; p < e; p += 8) {
        const int m = min(8, e - p);
        if (m <= 1)
            gemv_rows_w<T, 1, RW>(src0, ldw, sbuf[wid], a, rows, C, N, K, n0, p, m);
        else if (m <= 2)
            gemv_rows_w<T, 2, RW>(src0, ldw, sbuf[wid], a, rows, C, N, K, n0, p, m);
        else
            for (int i = 0; i < RW; i++) {
                const uint8_t* src = src0 + i * ldw;
                if (m <= 4)
                    gemv_rows<T, 4>(src, sbuf[wid][0], a, rows, C, N, K, n0 + i, p, m);
                else
                    gemv_rows<T, 8>(src, sbuf[wid][0], a, rows, C, N, K, n0 + i, p, m);
            }
    }
}

// GEMV of 5-8 activation rows, two W rows per warp (gemv_rows_w): each activation chunk is loaded once for both, half
// the L1 traffic of k_gemv, which binds at these row counts (q6_K on the 3090 at 8 rows: ~430 GB/s). blockIdx.y: the pass
template <int T, int MR> __global__ void __launch_bounds__(128)
    k_gemv_w(const uint8_t* __restrict__ W, size_t ldw, CuAct a, float* __restrict__ C, int M, int N, int K) {
    using F = Fmt<T>;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;
    __shared__ uint4 sbuf[4][2][NV + 2];
    const int wid = threadIdx.x >> 5, n0 = (blockIdx.x * 4 + wid) * 2, m0 = blockIdx.y * MR;
    gemv_rows_w<T, MR, 2>(W + (size_t)n0 * ldw, ldw, sbuf[wid], a, nullptr, C, N, K, n0, m0, min(MR, M - m0));
}

// ---------------------------------------------------------------------------------------------
// GEMM on int8 tensor cores (mma.sync, sm_80+). Block BMT x 128 (BMT 128, or 32 and 16 for few rows: a MoE group's), K
// step 128, 8 warps of BMT / 2 x 32 (16 rows: 16 x 16). Raw weight blocks are staged in shared memory (cp.async,
// prefetched under the previous step's MMA, like the double-buffered A tile),
// then decoded there to int8 + scales. int32 sums run over each span of one float scale (up to 256, so across two
// K steps): mma accumulates directly, or with IS adds sub-scale * group sum. Each span then takes one fp32
// multiply-add per output.

constexpr int BM = 128, BN = 128, BK = 128, NT = 256, LDS = BK + 16;   // 144-byte rows: conflict-free ldmatrix

// exact int -> float for |x| < 2^22 on the int/fp32 pipes, ~13% faster than I2FP on GA10x / AD10x
__device__ __forceinline__ float i2f(int x) {
    return __int_as_float(x + 0x4B400000) - 12582912.0f;
}

__device__ __forceinline__ void mma_k32(const uint32_t* a, uint32_t b0, uint32_t b1, int* c) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_k16(uint32_t a0, uint32_t a1, uint32_t b0, int* c) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// raw weight stage: whole blocks covering at least BK elements. Rows are copied as the 16-byte pieces around them,
// keeping their alignment (decode starts at the row's offset lead; reads up to 15 bytes past the last row, so W
// needs 16 bytes of tail padding).
template <int T, int BMT = BM> struct Stage {
    using F = Fmt<T>;
    static constexpr int SK = F::QK > BK ? F::QK : BK, BYTES = F::BY * SK / F::QK;
    static constexpr bool V16 = BYTES % 16 == 0;
    static constexpr int NV = V16 ? BYTES / 16 : (BYTES + 30) / 16, LD = 16 * (NV | 1);   // odd: rows on distinct banks
    // FL: span of one fp32 step, FS: its slots per K step. Weight scales: s [BK / FS][BN], m (MIN), is (IS) [BK / G][BN]
    static constexpr int FL = F::SG, FS = FL < BK ? FL : BK;
    static constexpr int FA = BMT * BK / 32, FM = F::MIN ? BMT * BK / F::G : 0, FW = BN * (BK / FS + (F::MIN + F::IS) * BK / F::G);
    static constexpr size_t SMEM = (size_t)BN * LD + (size_t)(2 * BMT + BN) * LDS + 4 * (2 * (FA + FM) + FW);
};

// grouped (MoE experts, k_mma<T, true>): block z takes tile z < *n: group list[z] & 0xffff, its rows from BMT * (list[z] >> 16)
// of off[g] .. off[g + 1] (activation rows rows[p], or p if rows is null), weights at W + gslot[g] * wstride, output rows
// C[p]; no split K
struct Groups {
    const int *n, *list, *gslot, *off, *rows;
    size_t wstride;
};

template <int T, bool GR = false, int BMT = BM> __global__ void __launch_bounds__(NT)
    k_mma(const uint8_t* __restrict__ W, size_t ldw, CuAct a, float* __restrict__ C, int M, int N, int K, Groups gp = {}) {
    using F = Fmt<T>;
    using S = Stage<T, BMT>;
    constexpr int G = F::G, QK = F::QK, BY = F::BY, FL = S::FL, FS = S::FS;
    constexpr int WM = BMT > 16 ? 2 : 1, WN = 8 / WM;                       // warps over the rows, over the columns
    constexpr int WR = BMT / WM, MI = WR / 16, WC = BN / WN, NJ = WC / 8;   // a warp's rows and columns, their slices
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* sRaw = smem;
    int8_t *sA = (int8_t*)(smem + BN * S::LD), *sB = sA + 2 * BMT * LDS;
    float *sAf = (float*)(sB + BN * LDS), *sWs = sAf + 2 * (S::FA + S::FM), *sWm = sWs + BN * BK / FS;
    int* sWi = (int*)(sWm + (F::MIN ? BN * BK / G : 0));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN, g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * BN, nc = K / 32;
    int m0 = blockIdx.y * BMT;
    int rb = 0;   // grouped: the group's first position
    if (GR) {
        if ((int)blockIdx.z >= *gp.n)
            return;
        const int e = gp.list[blockIdx.z], z = e & 0xffff;
        m0 = (e >> 16) * BMT;
        rb = gp.off[z];
        M = gp.off[z + 1] - rb;
        W += (size_t)gp.gslot[z] * gp.wstride;
    }
    auto arow = [&](int r) { return GR ? (gp.rows ? gp.rows[rb + r] : rb + r) : r; };

    // split-K: block z takes the whole units (raw stages and scale spans) [z nu / KS, (z + 1) nu / KS), its partial
    // sums to C + z M N
    constexpr int US = (S::SK > FL ? S::SK : FL) / BK;
    const int kz = GR ? 0 : blockIdx.z, kn = GR ? 1 : gridDim.z;
    const int nu = K / BK / US, it0 = kz * nu / kn * US, it1 = (kz + 1) * nu / kn * US;
    if (!GR && gridDim.z > 1)
        C += (size_t)blockIdx.z * M * N;
    const uint8_t* W0 = W + (size_t)n0 * ldw;
    const int wlead = (int)((uintptr_t)W0 & 15);
    auto lead = [&](int r, int ks) { return S::V16 ? 0 : (int)(((unsigned)r * (unsigned)ldw + (unsigned)(ks / QK * BY) + wlead) & 15); };
    auto load_w = [&](int ks) {
        for (int i = tid; i < BN * S::NV; i += NT) {
            const int r = i / S::NV, j = i % S::NV;
            const uint8_t* src = W0 + (size_t)r * ldw + ks / QK * BY;
            cp16(sRaw + r * S::LD + 16 * j, src - lead(r, ks) + 16 * j, true);
        }
    };

    // per thread: A pieces i = tid + NT u (row i / (BK / 16)), scales (row i / (BK / 32)), mins (row i / (BK / G))
    auto load_a = [&](int k0, int buf) {
        int8_t* dA = sA + buf * BMT * LDS;
        for (int u = 0; u < (BMT * BK / 16 + NT - 1) / NT; u++) {
            const int i = tid + NT * u, r = i / (BK / 16), cb = i % (BK / 16);
            const bool ok = m0 + r < M;
            if (i < BMT * BK / 16)
                cp16(dA + r * LDS + 16 * cb, a.q + (size_t)arow(ok ? m0 + r : 0) * K + k0 + 16 * cb, ok);
        }

        float* df = sAf + buf * (S::FA + S::FM);
        for (int u = 0; u < (BMT * BK / 32 + NT - 1) / NT; u++) {
            const int i = tid + NT * u, r = i / (BK / 32), j = i % (BK / 32);
            const bool ok = m0 + r < M;
            if (i < BMT * BK / 32)
                cp4(df + r * (BK / 32) + j, a.s + (size_t)arow(ok ? m0 + r : 0) * nc + k0 / 32 + j, ok);
        }

        if (F::MIN)
            for (int u = 0; u < (BMT * BK / G + NT - 1) / NT; u++) {
                const int i = tid + NT * u, r = i / (BK / G), j = i % (BK / G);
                const bool ok = m0 + r < M;
                if (i < BMT * BK / G)
                    cp4(df + S::FA + r * (BK / G) + j, a.m + (size_t)arow(ok ? m0 + r : 0) * (K / G) + k0 / G + j, ok);
            }
    };

    float acc[MI][NJ][4] = {};
    int ia[MI][NJ][4] = {};
    load_w(it0 * BK);
    load_a(it0 * BK, 0);
    cp_commit();
    for (int it = it0; it < it1; it++) {
        const int k0 = it * BK, ks = k0 / S::SK * S::SK, buf = (it - it0) & 1;
        cp_wait<0>();
        __syncthreads();                        // A[it] and the raw stage landed; the previous MMA is done with sB
        constexpr int ND = BN * BK / 32 / NT;   // chunks per thread, decoded together for ILP
        Q32 qd[ND];
        for (int u = 0; u < ND; u++) {
            const int i = tid + NT * u, col = i / (BK / 32), ch = i % (BK / 32);
            qd[u] = dec_at<T>(sRaw + col * S::LD + lead(col, ks), k0 - ks + 32 * ch);
        }

        for (int u = 0; u < ND; u++) {
            const int i = tid + NT * u, col = i / (BK / 32), ch = i % (BK / 32);
            const Q32& q = qd[u];
            int4* d = (int4*)(sB + col * LDS + 32 * ch);
            d[0] = make_int4(q.w[0], q.w[1], q.w[2], q.w[3]);
            d[1] = make_int4(q.w[4], q.w[5], q.w[6], q.w[7]);
            if (32 * ch % FS == 0)
                sWs[32 * ch / FS * BN + col] = q.s[0];
            if (FS == 16)
                sWs[(2 * ch + 1) * BN + col] = q.s[1];
            for (int h = 0; h < 32 / G; h++) {
                const int j = (32 * ch / G + h) * BN + col;
                if (F::MIN)
                    sWm[j] = q.m[h];
                if (F::IS)
                    sWi[j] = q.is[h];
            }
        }

        __syncthreads();      // sB ready, sRaw free after its stage's last decode
        if (it + 1 < it1) {   // prefetch under the MMA below
            if ((k0 + BK) % S::SK == 0)
                load_w(k0 + BK);
            load_a(k0 + BK, buf ^ 1);
            cp_commit();
        }

        const int8_t* cA = sA + buf * BMT * LDS;
        const float *cAs = sAf + buf * (S::FA + S::FM), *cAm = cAs + S::FA;
        const int cc = wn * WC + 2 * t;   // + 8 nj: this thread's column pair
        auto flush = [&](int kf) {        // span done: int32 -> fp32 with the scales at kf in this step
            float sa[MI][2], sw[NJ][2];
            for (int mi = 0; mi < MI; mi++)
                for (int e = 0; e < 2; e++)   // constant over FL
                    sa[mi][e] = cAs[(wm * WR + mi * 16 + g + 8 * e) * (BK / 32) + kf / 32];
            for (int nj = 0; nj < NJ; nj++) {
                const float2 v = *(const float2*)(sWs + kf / FS * BN + cc + 8 * nj);
                sw[nj][0] = v.x;
                sw[nj][1] = v.y;
            }

            for (int mi = 0; mi < MI; mi++)
                for (int nj = 0; nj < NJ; nj++)
                    for (int e = 0; e < 4; e++) {
                        const int x = ia[mi][nj][e];
                        acc[mi][nj][e] += (FL <= 32 ? i2f(x) : __int2float_rn(x)) * (sa[mi][e >> 1] * sw[nj][e & 1]);
                        ia[mi][nj][e] = 0;
                    }
        };

        for (int ch = 0; ch < BK / 32; ch++) {
            uint32_t af[MI][4], bf[NJ][2];
            for (int mi = 0; mi < MI; mi++)
                ldsm4(af[mi], cA + (wm * WR + mi * 16 + (lane & 15)) * LDS + 32 * ch + (lane >> 4) * 16);
            for (int p = 0; p < NJ / 2; p++) {
                uint32_t x[4];
                ldsm4(x, sB + (wn * WC + p * 16 + (lane >> 4) * 8 + (lane & 7)) * LDS + 32 * ch + (lane >> 3 & 1) * 16);
                bf[2 * p][0] = x[0];
                bf[2 * p][1] = x[1];
                bf[2 * p + 1][0] = x[2];
                bf[2 * p + 1][1] = x[3];
            }
#pragma unroll
            for (int h = 0; h < 32 / G; h++) {   // scale groups in this chunk
                const int gi = 32 * ch / G + h;
                int is[NJ][2];
                if (F::IS)
                    for (int nj = 0; nj < NJ; nj++) {
                        const int2 v = *(const int2*)(sWi + gi * BN + cc + 8 * nj);
                        is[nj][0] = v.x;
                        is[nj][1] = v.y;
                    }
                for (int mi = 0; mi < MI; mi++)
                    for (int nj = 0; nj < NJ; nj++) {
                        int z[4] = {}, *d = F::IS ? z : ia[mi][nj];
                        if (G == 32)
                            mma_k32(af[mi], bf[nj][0], bf[nj][1], d);
                        else
                            mma_k16(af[mi][2 * h], af[mi][2 * h + 1], bf[nj][h], d);
                        if (F::IS)
                            for (int e = 0; e < 4; e++)
                                ia[mi][nj][e] += is[nj][e & 1] * z[e];
                    }
                if (F::MIN) {   // m_w * (s_a * sum a) per group
                    float mw[NJ][2], am[MI][2];
                    for (int nj = 0; nj < NJ; nj++) {
                        const float2 v = *(const float2*)(sWm + gi * BN + cc + 8 * nj);
                        mw[nj][0] = v.x;
                        mw[nj][1] = v.y;
                    }

                    for (int mi = 0; mi < MI; mi++)
                        for (int e = 0; e < 2; e++)
                            am[mi][e] = cAm[(wm * WR + mi * 16 + g + 8 * e) * (BK / G) + gi];
                    for (int mi = 0; mi < MI; mi++)
                        for (int nj = 0; nj < NJ; nj++)
                            for (int e = 0; e < 4; e++)
                                acc[mi][nj][e] += mw[nj][e & 1] * am[mi][e >> 1];
                }

                const int ke = 32 * ch + G * (h + 1);   // spans longer than BK end with a later step
                if (FL <= BK ? ke % FL == 0 : ke == BK && (k0 + BK) % FL == 0)
                    flush(FL <= BK ? ke - FL : 0);
            }
        }
    }

    for (int mi = 0; mi < MI; mi++)
        for (int nj = 0; nj < NJ; nj++) {
            const int r = m0 + wm * WR + mi * 16 + g, c = n0 + wn * WC + nj * 8 + 2 * t;
            if (r < M)
                *(float2*)(C + (size_t)(rb + r) * N + c) = make_float2(acc[mi][nj][0], acc[mi][nj][1]);
            if (r + 8 < M)
                *(float2*)(C + (size_t)(rb + r + 8) * N + c) = make_float2(acc[mi][nj][2], acc[mi][nj][3]);
        }
}

// ---------------------------------------------------------------------------------------------
// NVFP4 on the FP4 tensor cores (sm_120a code: FB_SM120A builds): weights and activations in E2M1 with a UE4M3 scale per 16,
// multiplied by mma.sync with block scaling. The raw weight blocks are the 16-row operand as they are: a lane's registers are
// words of the block's 64 values, the scale operand is its 4 scale bytes. The activations (cu_quant's CU_FP4) have the same
// order within each 16, and the 8 columns: up to 8 rows cost about what one does. cu_fp4_parts 2: an activation row is the sum
// of two such rows (adjacent columns), the second the first's rounding error. Block: 128 W rows (8 warps of 16) by up to
// 64 columns, 256 elements of K a step, the next step's copied under the MMAs.

constexpr int F4N = 128, F4C = 8, F4M = 8 * F4C, F4K = 256, F4T = 256;   // W rows, MMAs, their columns, K step, threads
constexpr int F4W = F4K / 64 * 36, F4P = F4K / 32;                       // a step's bytes of a W row, 16-byte pieces of a column
constexpr int F4L = F4W, F4A = 16 * F4P + 16;                            // their strides in a stage (144: conflict-free loads)
constexpr int F4S = F4N * F4L + F4M * (F4A + F4K / 16);                  // a stage: weights, activations, their scales

// E2M1 with a scale per 16 as UE4M3 times the column's float a.s[c]: values in a.q (K / 2 bytes a column), scales in a.m
// (K / 16), column c = H r + h of row r. A block per row, a thread per 16
__global__ void __launch_bounds__(F4T) k_quant_fp4(const float* __restrict__ A, CuAct a, int K, int H) {
    __shared__ float wmax[F4T / 32];
    const int r = blockIdx.x, tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, w = tid >> 5;
    const float4* x = (const float4*)(A + (size_t)r * K + 16 * tid);
    float v[16];
    for (int i = 0; i < 4; i++) {
        const float4 f = x[i];
        v[4 * i] = f.x;
        v[4 * i + 1] = f.y;
        v[4 * i + 2] = f.z;
        v[4 * i + 3] = f.w;
    }

    for (int h = 0; h < H; h++) {
        float amax = 0;
        for (int i = 0; i < 16; i++)
            amax = fmaxf(amax, fabsf(v[i]));
        float m = amax;
        for (int o = 16; o; o >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (lane == 0)
            wmax[w] = m;
        __syncthreads();
        for (int i = 0; i < nt / 32; i++)
            m = fmaxf(m, wmax[i]);
        __syncthreads();

        // the column's float puts its largest scale at 128; a scale's nearest UE4M3 from 2^-6 up: its exponent and 3 bits
        const float gs = m / (6 * 128.0f);
        int c = 0;
        float s = 0;
        if (amax > 0) {
            c = ((__float_as_int(amax / (6 * gs)) + (1 << 19)) >> 20) - (120 << 3);
            c = c < 8 ? 8 : c;
            s = gs * __int_as_float((c + (120 << 3)) << 20);
        }

        uint32_t q[2] = {};
        for (int i = 0; i < 16 && s > 0; i++) {   // to the nearest of 0 .5 1 1.5 2 3 4 6
            const float y = fabsf(v[i]) / s;
            const int e = min(7, __float2int_rn(y < 2 ? 2 * y : y < 4 ? y + 2 : 0.5f * y + 4));
            q[i % 8 / 4] |= (uint32_t)(e | (v[i] < 0 ? 8 : 0)) << (8 * (i % 4) + 4 * (i / 8));
            v[i] -= copysignf(s * (e < 4 ? 0.5f * e : e < 6 ? e - 2.0f : 2.0f * e - 8), v[i]);
        }

        const size_t o = (size_t)r * H + h;
        ((uint2*)(a.q + o * (K / 2)))[tid] = make_uint2(q[0], q[1]);
        ((uint8_t*)a.m + o * (K / 16))[tid] = (uint8_t)c;
        if (tid == 0)
            a.s[o] = gs;
    }
}

// 16 rows of a by 8 of b, 64 of K. sa: lanes with t 0 and 1 give the scales of rows g and g + 8; sb: t 0 gives column g's
__device__ __forceinline__ void mma_fp4(const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, float* c) {
#ifdef __CUDA_ARCH_FEAT_SM120_ALL
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%12}, {%11}, {%12,%12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "h"((unsigned short)0));
#endif
}

// block (x, y): W rows 128 x .., activation rows 64 / H y ..; grouped: block z takes tile z < *n, 64 / H rows of a group (Groups)
template <bool GR, int H> __global__ void __launch_bounds__(F4T)
    k_fp4(const uint8_t* __restrict__ W, size_t ldw, CuAct a, float* __restrict__ C, int M, int N, int K, Groups gp) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, t = lane & 3, n0 = blockIdx.x * F4N;
    int p0 = blockIdx.y * (F4M / H), pe = M;
    if (GR) {
        if ((int)blockIdx.z >= *gp.n)
            return;
        const int e = gp.list[blockIdx.z], z = e & 0xffff;
        p0 = gp.off[z] + (e >> 16) * (F4M / H);
        pe = gp.off[z + 1];
        W += (size_t)gp.gslot[z] * gp.wstride;
    }

    const int m = min(F4M, (pe - p0) * H), mc = (m + 7) / 8;   // columns
    auto arow = [&](int c) { return (size_t)(GR && gp.rows ? gp.rows[p0 + c / H] : p0 + c / H) * H + c % H; };
    const uint8_t* W0 = W + (size_t)n0 * ldw;
    constexpr int NA = F4M * F4P / F4T;
    const int8_t* aq[NA];   // this thread's activation pieces
    for (int i = 0; i < NA; i++) {
        const int j = tid + F4T * i;
        aq[i] = j / F4P < m ? a.q + arow(j / F4P) * (K / 2) + 16 * (j % F4P) : nullptr;
    }
    const uint8_t* as = tid < m ? (const uint8_t*)a.m + arow(tid) * (K / 16) : nullptr;
    auto load = [&](int it, uint8_t* d) {
        const uint8_t* w = W0 + it * F4W;
        for (int i = tid; i < F4N * F4W / 16; i += F4T)
            cp16(d + i / (F4W / 16) * F4L + 16 * (i % (F4W / 16)), w + (size_t)(i / (F4W / 16)) * ldw + 16 * (i % (F4W / 16)), true);
        d += F4N * F4L;
        for (int i = 0; i < NA; i++)
            if (aq[i])
                cp16(d + (tid + F4T * i) / F4P * F4A + 16 * (tid % F4P), aq[i] + it * (F4K / 2), true);
        if (as)
            cp16(d + F4M * F4A + 16 * tid, as + it * (F4K / 16), true);
        cp_commit();
    };

    float acc[F4C][4] = {};
    const int ni = K / F4K;
    load(0, smem);
    for (int it = 0; it < ni; it++) {
        const uint8_t* d = smem + (it & 1) * F4S;
        cp_wait<0>();
        __syncthreads();   // this step landed, the last one's stage is free
        if (it + 1 < ni)
            load(it + 1, smem + (~it & 1) * F4S);

        const uint32_t* w = (const uint32_t*)(d + (wid * 16 + g) * F4L);
        const uint8_t* sa = d + F4N * F4L;
        const uint32_t* ss = (const uint32_t*)(sa + F4M * F4A) + g * (F4K / 64);
        for (int k = 0; k < F4K / 64; k++, w += 9) {
            const uint32_t* w8 = w + 8 * F4L / 4;
            const uint32_t x[4] = { w[1 + t], w8[1 + t], w[5 + t], w8[5 + t] }, sw = t == 1 ? w8[0] : w[0];
#pragma unroll
            for (int c = 0; c < F4C; c += 2)
                if (c < mc) {
                    uint32_t y[4];
                    ldsm4(y, sa + (8 * c + (lane >> 4) * 8 + (lane & 7)) * F4A + 32 * k + (lane >> 3 & 1) * 16);
                    mma_fp4(x, y[0], y[1], sw, ss[8 * c * (F4K / 64) + k], acc[c]);
                    mma_fp4(x, y[2], y[3], sw, ss[8 * (c + 1) * (F4K / 64) + k], acc[c + 1]);
                }
        }
    }

#pragma unroll
    for (int c = 0; c < F4C; c++)
        for (int e = 0; e < 2; e += H) {
            const int r = 8 * c + 2 * t + e;
            if (r < m) {
                const float s = a.s[arow(r)], s1 = H == 2 ? a.s[arow(r + 1)] : 0;
                float* y = C + (size_t)(p0 + r / H) * N + n0 + wid * 16 + g;
                y[0] = s * acc[c][e] + (H == 2 ? s1 * acc[c][1] : 0);
                y[8] = s * acc[c][2 + e] + (H == 2 ? s1 * acc[c][3] : 0);
            }
        }
}

// ---------------------------------------------------------------------------------------------
static float* g_ws[16];
static int* g_cnt[16];
static int g_sms[16];

// few rows (M <= 8 MC) on the tensor cores: W is the MMA's 16-row operand, the activations (cu_quant's CU_FEW order) its 8
// columns. One block an SM, 8 warps of 16 W rows that step through K together, 256 elements at a time, the raw weights and
// the activations of the steps ahead copied meanwhile. The steps of all 128-row groups of the matrices form one line, cut
// evenly between the blocks; blocks that share a group leave their sums in ws, and the last one adds them up.

constexpr int FW = 8, FN = 16 * FW;   // warps, a group's W rows

__device__ __forceinline__ void mma_u32(const uint32_t* a, uint32_t b0, uint32_t b1, int* c) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// __byte_perm with the selectors' sign bits (8: the byte's sign, eight times), which it masks
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t y;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(y) : "r"(a), "r"(b), "r"(sel));
    return y;
}

// byte i of x, extended by zeros or its sign
__device__ __forceinline__ int ubyte(uint32_t x, int i) {
    return __byte_perm(x, 0, 0x4440 + i);
}
__device__ __forceinline__ int sbyte(uint32_t x, int i) {
    return prmt(x, 0, 0x8880 + 0x1111 * i);
}

// a step's activations: in shared memory their rows of 256 bytes, every other one turned by 64 (conflict-free loads); this
// lane's operands of columns 8 c .., their scales and the groups' sums
template <int MC> struct FewAct {
    const uint8_t* p;
    int g, t;
    float s[MC][2];

    static __device__ __forceinline__ int at(int m, int i) { return m * 256 + (16 * i ^ (m & 1) * 64); }
    __device__ __forceinline__ uint4 q(int c, int j) const { return *(const uint4*)(p + at(8 * c + g, 4 * j + t)); }   // elements 64 j ..
    __device__ __forceinline__ uint32_t sum(int c, int lo) const {
        return ((const uint32_t*)(p + 8 * MC * 256))[(8 * c + g) * 8 + 4 * lo + t];
    }

    // acc += s_a (d x - dm (mins . sums)); m: this lane's 4 mins of rows g and g + 8
    template <bool MIN>
    __device__ __forceinline__ void add(float (*acc)[4], int (*x)[4], const float* d, const float* dm, const uint32_t* m) const {
        for (int c = 0; c < MC; c++) {
            int hi[4] = {}, lo[4] = {};
            if (MIN) {
                mma_k16(m[0], m[1], sum(c, 0), hi);
                mma_k16(m[0], m[1], sum(c, 1), lo);
            }
            for (int e = 0; e < 4; e++) {
                float v = d[e >> 1] * (float)x[c][e];
                if (MIN)
                    v -= dm[e >> 1] * (float)(hi[e] * 64 + lo[e]);
                acc[c][e] += s[c][e & 1] * v;
            }
        }
    }
};

// what lane t decodes of a weight block: word(c, h), its elements 32 c + 16 h + 4 t .. (ZIP: those of h 0 and 1 in turns), and
// their sub-scale is(c, h) (G 16: one per h; 0: in the words), the block's float scale d; with mins their scale dm and the
// lane's 4 of them m. TB: the bytes of the type's codebook, tab its copy in shared memory
template <int T> struct FewDec;

struct FewD {
    static constexpr int TB = 0, G = 32;
    static constexpr bool ZIP = false;
    static __device__ __forceinline__ const void* grid() { return nullptr; }
    float d, dm;
    uint32_t t, m;
};

template <> struct FewDec<T_Q2_K> : FewD {
    static constexpr int G = 0;
    uint32_t v[4], s[4];

    __device__ __forceinline__ void load(const uint8_t* b, int t) {
        const uint32_t* p = (const uint32_t*)b;
        for (int i = 0; i < 4; i++) {
            v[i] = p[4 + 4 * i + t];
            s[i] = p[i] & 0x0f0f0f0f;
        }
        m = p[t] >> 4 & 0x0f0f0f0f;
        d = h2f(b + 80);
        dm = h2f(b + 82);
    }
    __device__ __forceinline__ uint32_t word(const uint8_t*, int c, int h) const {
        return (v[c / 4 * 2 + h] >> 2 * (c % 4) & 0x03030303) * ubyte(s[c / 2], c % 2 * 2 + h);
    }
    __device__ __forceinline__ int is(int, int) const { return 1; }
};

template <> struct FewDec<T_Q6_K> : FewD {   // 4 (q - 32)
    static constexpr int G = 16;
    const uint32_t* p;
    uint32_t o, s[4];

    __device__ __forceinline__ uint32_t at(int i) const { return __funnelshift_r(p[i], p[i + 1], o); }   // blocks are 2-byte aligned
    __device__ __forceinline__ void load(const uint8_t* b, int t_) {
        t = t_;
        o = ((uint32_t)(uintptr_t)b & 2) * 8;
        p = (const uint32_t*)(b - o / 8);
        for (int i = 0; i < 4; i++)
            s[i] = at(48 + i);
        d = h2f(b + 208) * 0.25f;
    }
    __device__ __forceinline__ uint32_t word(const uint8_t*, int c, int h) const {
        const uint32_t l = at(c / 4 * 16 + c % 2 * 8 + 4 * h + t), u = at(32 + c / 4 * 8 + 4 * h + t);
        return (((c % 4 < 2 ? l << 2 : l >> 2) & 0x3c3c3c3c) | (u << (6 - 2 * (c % 4)) & 0xc0c0c0c0)) ^ 0x80808080;
    }
    __device__ __forceinline__ int is(int c, int h) const { return sbyte(s[c / 2], c % 2 * 2 + h); }
};

template <> struct FewDec<T_IQ4_XS> : FewD {
    static constexpr bool ZIP = true;
    uint32_t v[8], sl, sh;

    __device__ __forceinline__ void load(const uint8_t* b, int t) {
        const uint32_t* p = (const uint32_t*)b;
        for (int i = 0; i < 8; i++)
            v[i] = p[2 + 4 * i + t];
        sh = p[0] >> 16;
        sl = p[1];
        d = h2f(b);
    }
    __device__ __forceinline__ uint32_t word(const uint8_t*, int c, int h) const {   // a nibble selects its value's byte
        const uint32_t n = v[c] >> 16 * h, s = n & 0x7777, neg = prmt(0x55555555, 0x55555555, n) * 3;
        return (prmt(B4(-127, -104, -83, -65), B4(-49, -35, -22, -10), s) & neg) | (prmt(B4(1, 13, 25, 38), B4(53, 69, 89, 113), s) & ~neg);
    }
    __device__ __forceinline__ int is(int c, int) const { return ((sl >> 4 * c & 15) | (sh >> 2 * c & 3) << 4) - 32; }
};

template <> struct FewDec<T_IQ3_S> : FewD {
    static constexpr int TB = 2048;
    static __device__ __forceinline__ const void* grid() { return g_iq3s; }
    uint32_t v[27], q[2][2];

    __device__ __forceinline__ void load(const uint8_t* b, int t_) {
        t = t_;
        ldw<27>(b + 2, v);
        d = h2f(b);
        for (int i = 0; i < 2; i++)
            for (int h = 0; h < 2; h++)
                q[h][i] = v[16 + i] >> t >> 4 * h & 0x01010101;   // the indices' high bits
    }
    __device__ __forceinline__ uint32_t word(const uint8_t* tab, int c, int h) const {
        const uint32_t i = prmt(v[2 * c + h], q[h][c / 4], 0xcc40 + (c % 4 << 4) + t);
        return sgn4(((const uint32_t*)tab)[i], v[18 + c] >> 4 * t >> 16 * h);
    }
    __device__ __forceinline__ int is(int c, int) const { return 1 + 2 * (v[26] >> 4 * c & 15); }
};

template <> struct FewDec<T_IQ3_XXS> : FewD {
    static constexpr int TB = 1024;
    static __device__ __forceinline__ const void* grid() { return g_iq3xxs; }
    uint32_t v[24];

    __device__ __forceinline__ void load(const uint8_t* b, int t_) {
        t = t_;
        ldw<24>(b + 2, v);
        d = h2f(b) * 0.25f;
    }
    __device__ __forceinline__ uint32_t word(const uint8_t* tab, int c, int h) const {
        return sgn4(((const uint32_t*)tab)[ubyte(v[2 * c + h], t)], sign7(v[16 + c] >> 14 * h >> 7 * (t / 2) & 127) >> 4 * (t & 1));
    }
    __device__ __forceinline__ int is(int c, int) const { return 2 * (v[16 + c] >> 28) + 1; }
};

// codebooks of 8 elements: entry 2 h + t / 2 of chunk c, its half t % 2
template <> struct FewDec<T_IQ2_XXS> : FewD {
    static constexpr int TB = 2048;
    static __device__ __forceinline__ const void* grid() { return g_iq2xxs; }
    uint32_t v[16];

    __device__ __forceinline__ void load(const uint8_t* b, int t_) {
        t = t_;
        ldw<16>(b + 2, v);
        d = h2f(b) * 0.125f;
    }
    __device__ __forceinline__ uint32_t word(const uint8_t* tab, int c, int h) const {
        const uint32_t sg = sign7(v[2 * c + 1] >> 14 * h >> 7 * (t / 2) & 127);
        return sgn4(((const uint32_t*)tab)[2 * ubyte(v[2 * c], 2 * h + t / 2) + (t & 1)], sg >> 4 * (t & 1));
    }
    __device__ __forceinline__ int is(int c, int) const { return 2 * (v[2 * c + 1] >> 28) + 1; }
};

template <> struct FewDec<T_IQ2_XS> : FewD {
    static constexpr int TB = 4096, G = 16;
    static __device__ __forceinline__ const void* grid() { return g_iq2xs; }
    uint32_t v[18];

    __device__ __forceinline__ void load(const uint8_t* b, int t_) {
        t = t_;
        ldw<18>(b + 2, v);
        d = h2f(b) * 0.125f;
    }
    __device__ __forceinline__ uint32_t word(const uint8_t* tab, int c, int h) const {
        const uint32_t e = v[2 * c + h] >> 16 * (t / 2);
        return sgn4(((const uint32_t*)tab)[2 * (e & 511) + (t & 1)], sign7(e >> 9 & 127) >> 4 * (t & 1));
    }
    __device__ __forceinline__ int is(int c, int h) const { return 2 * (v[16 + c / 4] >> (c % 4 * 8 + 4 * h) & 15) + 1; }
};

template <> struct FewDec<T_IQ2_S> : FewD {
    static constexpr int TB = 8192, G = 16;
    static __device__ __forceinline__ const void* grid() { return g_iq2s; }
    uint32_t v[20];

    __device__ __forceinline__ void load(const uint8_t* b, int t_) {
        t = t_;
        ldw<20>(b + 2, v);
        d = h2f(b) * 0.125f;
    }
    __device__ __forceinline__ uint32_t word(const uint8_t* tab, int c, int h) const {
        const int l = 2 * h + t / 2;
        const uint32_t i = ubyte(v[c], l) | (v[16 + c / 4] >> c % 4 * 8 >> 2 * l & 3) << 8;
        return sgn4(((const uint32_t*)tab)[2 * i + (t & 1)], v[8 + c] >> 4 * t >> 16 * h);
    }
    __device__ __forceinline__ int is(int c, int h) const { return 2 * (v[18 + c / 4] >> (c % 4 * 8 + 4 * h) & 15) + 1; }
};

template <> struct FewDec<T_IQ1_S> : FewD {
    static constexpr int TB = 16384;
    static __device__ __forceinline__ const void* grid() { return g_iq1s; }
    uint32_t v[12];

    __device__ __forceinline__ void load(const uint8_t* b, int t_) {
        t = t_;
        ldw<12>(b + 2, v);
        d = h2f(b) * 0.125f;
    }
    __device__ __forceinline__ uint32_t word(const uint8_t* tab, int c, int h) const {
        const int l = 2 * h + t / 2;
        const uint32_t q = v[8 + c / 2] >> 16 * (c % 2), i = ubyte(v[c], l) | (q >> 3 * l & 7) << 8;
        return iq1w(((const uint32_t*)tab)[2 * i + (t & 1)], q & 0x8000 ? 0xfefefeffu : 0x01010101u);
    }
    __device__ __forceinline__ int is(int c, int) const { return 2 * (v[8 + c / 2] >> (16 * (c % 2) + 12) & 7) + 1; }
};

template <> struct FewDec<T_IQ1_M> : FewD {
    static constexpr int TB = 16384, G = 16;
    static __device__ __forceinline__ const void* grid() { return g_iq1s; }
    uint32_t v[14];

    __device__ __forceinline__ void load(const uint8_t* b, int t_) {
        t = t_;
        ldw<14, 8>(b, v);
        const uint32_t dh = (v[12] >> 12 & 0xf) | (v[12] >> 24 & 0xf0) | (v[13] >> 4 & 0xf00) | (v[13] >> 16 & 0xf000);
        d = __half2float(__ushort_as_half((unsigned short)dh)) * 0.125f;
    }
    __device__ __forceinline__ uint32_t word(const uint8_t* tab, int c, int h) const {
        const int l = 2 * h + t / 2;
        const uint32_t q = v[8 + c / 2] >> 16 * (c % 2) >> 4 * l, i = ubyte(v[c], l) | (q & 7) << 8;
        return iq1w(((const uint32_t*)tab)[2 * i + (t & 1)], q & 8 ? 0xfefefeffu : 0x01010101u);
    }
    __device__ __forceinline__ int is(int c, int h) const { return 2 * (v[12 + c / 4] >> (c / 2 % 2 * 16 + c % 2 * 6 + 3 * h) & 7) + 1; }
};

// one step of a warp's 16 rows, row(r) the block of row r
template <int T, int MC> struct FewStep {
    template <class R> static __device__ __forceinline__ void add(R row, const uint8_t* tab, const FewAct<MC>& a, int, float (*acc)[4]) {
        using F = FewDec<T>;
        F r[2];
        for (int e = 0; e < 2; e++)
            r[e].load(row(a.g + 8 * e), a.t);

        int x[MC][4] = {};
#pragma unroll
        for (int j = 0; j < 4; j++) {   // 64 elements
            uint4 y[MC];
            for (int c = 0; c < MC; c++)
                y[c] = a.q(c, j);
#pragma unroll
            for (int f = 0; f < 2; f++) {
                const int ch = 2 * j + f;
                const uint32_t w[4] = { r[0].word(tab, ch, 0), r[1].word(tab, ch, 0), r[0].word(tab, ch, 1), r[1].word(tab, ch, 1) };
                const int s[2][2] = { { r[0].is(ch, 0), r[1].is(ch, 0) }, { r[0].is(ch, 1), r[1].is(ch, 1) } };
                for (int c = 0; c < MC; c++) {
                    const uint32_t b0 = f ? y[c].z : y[c].x, b1 = f ? y[c].w : y[c].y;
                    if (F::G == 0) {
                        mma_k32(w, b0, b1, x[c]);
                        continue;
                    }
                    int z[2][4] = {};
                    if (F::G == 16) {
                        mma_k16(w[0], w[1], b0, z[0]);
                        mma_k16(w[2], w[3], b1, z[1]);
                    } else {
                        mma_k32(w, F::ZIP ? __byte_perm(b0, b1, 0x5140) : b0, F::ZIP ? __byte_perm(b0, b1, 0x7362) : b1, z[0]);
                    }
                    for (int h = 0; h < (F::G == 16 ? 2 : 1); h++)
                        for (int e = 0; e < 4; e++)
                            x[c][e] += s[h][e >> 1] * z[h][e];
                }
            }
        }

        const float d[2] = { r[0].d, r[1].d }, dm[2] = { r[0].dm, r[1].dm };
        const uint32_t m[2] = { r[0].m, r[1].m };
        a.template add<Fmt<T>::MIN>(acc, x, d, dm, m);
    }
};

template <> struct FewDec<T_Q4_K> : FewD {};
template <int MC> struct FewStep<T_Q4_K, MC> {
    template <class R> static __device__ __forceinline__ void add(R row, const uint8_t*, const FewAct<MC>& a, int lane, float (*acc)[4]) {
        const uint8_t *p = row((lane & 7) + (lane >> 4) * 8) + 16 + (lane >> 3 & 1) * 16, *pr[2] = { row(a.g), row(a.g + 8) };
        uint32_t sc[2][2], mn[2];
        float d[2], dm[2];
        for (int e = 0; e < 2; e++) {
            const uint4 h = *(const uint4*)pr[e];
            sc[e][0] = h.y & 0x3f3f3f3f;
            sc[e][1] = (h.w & 0x0f0f0f0f) | (h.y >> 2 & 0x30303030);
            const uint32_t m = a.t < 2 ? h.z & 0x3f3f3f3f : (h.w >> 4 & 0x0f0f0f0f) | (h.z >> 2 & 0x30303030);
            mn[e] = __byte_perm(m, 0, a.t & 1 ? 0x3322 : 0x1100);
            d[e] = __half2float(__ushort_as_half((unsigned short)h.x)) * 0.0625f;
            dm[e] = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
        }

        int x[MC][4] = {};
#pragma unroll
        for (int j = 0; j < 4; j++) {   // 64 elements: 32 bytes a row
            uint4 y[MC];
            for (int c = 0; c < MC; c++)
                y[c] = a.q(c, j);
            uint32_t v[4];
            ldsm4(v, p + 32 * j);
#pragma unroll
            for (int f = 0; f < 2; f++) {   // the low nibbles, then the high ones, times 16
                const uint32_t mk = f ? 0xf0f0f0f0 : 0x0f0f0f0f, w[4] = { v[0] & mk, v[2] & mk, v[1] & mk, v[3] & mk };
                const int s0 = ubyte(sc[0][j / 2], j % 2 * 2 + f) << (4 - 4 * f), s1 = ubyte(sc[1][j / 2], j % 2 * 2 + f) << (4 - 4 * f);
                for (int c = 0; c < MC; c++) {
                    int z[4] = {};
                    mma_u32(w, f ? y[c].z : y[c].x, f ? y[c].w : y[c].y, z);
                    for (int e = 0; e < 4; e++)
                        x[c][e] += (e < 2 ? s0 : s1) * z[e];
                }
            }
        }

        a.template add<true>(acc, x, d, dm, mn);
    }
};

// the shape for weight type T: copies of D blocks of each row, in NP 16-byte pieces, two of them in shared memory, with
// D + 1 steps' activations and the codebook
template <int T, int MC> struct FewS {
    using F = Fmt<T>;
    static constexpr int pieces(int d) { return F::BY * d % 16 ? (F::BY * d + 14 + 15) / 16 : F::BY * d / 16; }
    static constexpr int SQ = 8 * MC * 256, SA = SQ + (F::MIN ? 8 * MC * 32 : 0), TB = FewDec<T>::TB;
    static constexpr int smem(int d) { return 2 * FN * pieces(d) * 16 + (d + 1) * SA + TB; }
    static constexpr int D = smem(2) <= 101376 ? 2 : 1, BY = F::BY, RB = BY * D, NP = pieces(D), SW = FN * NP * 16, SMEM = smem(D);
    static constexpr bool V16 = RB % 16 == 0;
};

template <int T, int MC> __global__ void __launch_bounds__(FW * 32)
    k_few(CuMats ms, size_t ldw, CuAct a, int M, int K, float* ws, int* cnt) {
    using S = FewS<T, MC>;
    constexpr int D = S::D, NP = S::NP, NA = D + 1, NW = (16 * NP + 31) / 32, NQ = (8 * MC * 16 + FW * 32 - 1) / (FW * 32);
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t *sA = smem + 2 * S::SW, *tab = sA + NA * S::SA;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, t = lane & 3, kb = K / 256;
    auto groups = [&](int i) { return (ms.N[i] + FN - 1) / FN; };
    const int B = gridDim.x, tot = (groups(0) + groups(1) + groups(2) + groups(3)) * (kb / D);   // copies of D blocks
    auto start = [&](int i) { return i * tot / B * D; };
    auto owner = [&](int x) { return ((x / D + 1) * B - 1) / tot; };   // the block that takes step x
    const int x0 = start(blockIdx.x), x1 = start(blockIdx.x + 1);

    // group gr: its matrix (by constant indices: others would copy ms to the stack), this warp's first row and how many of
    // its 16 exist
    struct At {
        const uint8_t* W;
        float* C;
        int N, r, n;
    };
    auto at = [&](int gr) {
        At q = {};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if (gr >= 0 && gr < groups(i))
                q = { ms.W[i] + (size_t)(gr * FN + wid * 16) * ldw, ms.C[i], ms.N[i], gr * FN + wid * 16, 0 };
            gr -= groups(i);
        }
        q.n = max(0, min(16, q.N - q.r));
        return q;
    };

    // the copies: their group, block and buffer; each thread's pieces are the same in every one
    int wg = x0 / kb, wk = x0 % kb, ak = wk, wst = 0, ast = 0, ow[NW], oa[NQ], da[NQ], wl = 0;
    bool ma[NQ];
    const uint8_t* w = nullptr;
    for (int u = 0; u < NW; u++)
        ow[u] = (lane + 32 * u) / NP * (int)ldw + (S::V16 ? (lane + 32 * u) % NP * 16 : 0);
    for (int u = 0; u < NQ; u++) {
        const int i = tid + FW * 32 * u, m = i / 16;
        ma[u] = m < M;
        oa[u] = (m < M ? m : 0) * K + 16 * (i % 16);
        da[u] = FewAct<MC>::at(m, i % 16);
    }
    const int om = (tid / 2 < M ? tid / 2 : 0) * kb * 32 + tid % 2 * 16;
    int os[MC][2];   // this lane's scales
    for (int c = 0; c < MC; c++)
        for (int e = 0; e < 2; e++)
            os[c][e] = (8 * c + 2 * t + e < M ? 8 * c + 2 * t + e : 0) * (K / 32);
    auto lead = [&](const uint8_t* q) { return S::V16 ? 0 : (int)((uintptr_t)q & 15); };
    auto load_w = [&]() {
        if (!w) {
            const At q = at(wg);
            w = q.W + wk * S::BY;
            wl = q.n * (int)ldw;
        }
        uint8_t* d = smem + wst * S::SW + (wid * 16 * NP + lane) * 16;
#pragma unroll
        for (int u = 0; u < NW; u++)
            if (16 * NP % 32 == 0 || lane + 32 * u < 16 * NP) {
                const uint8_t* q = w + ow[u];
                cp16(d + 512 * u, S::V16 ? q : q - lead(q) + (lane + 32 * u) % NP * 16, ow[u] < wl);
            }
        wst ^= 1;
        w += S::RB;
        if ((wk += D) == kb) {
            wk = 0;
            wg++;
            w = nullptr;
        }
    };
    auto load_a = [&]() {
#pragma unroll
        for (int u = 0; u < NQ; u++)
            if (8 * MC * 16 % (FW * 32) == 0 || tid + FW * 32 * u < 8 * MC * 16)
                cp16(sA + ast * S::SA + da[u], a.q + oa[u] + 256 * ak, ma[u]);
        if (Fmt<T>::MIN && tid < 8 * MC * 2)
            cp16(sA + ast * S::SA + S::SQ + 16 * tid, (const uint8_t*)a.m + om + 32 * ak, tid / 2 < M);
        ast = ast == NA - 1 ? 0 : ast + 1;
        ak = ak == kb - 1 ? 0 : ak + 1;
    };

    for (int i = tid; i < S::TB / 16; i += FW * 32)
        ((uint4*)tab)[i] = ((const uint4*)FewDec<T>::grid())[i];
    float acc[MC][4] = {};
    load_w();
    for (int i = 0; i < D; i++) {
        load_a();
        cp_commit();
    }
    FewAct<MC> y = { sA, g, t };
    float sn[MC][2];   // the next step's scales
    for (int c = 0; c < MC; c++)
        for (int e = 0; e < 2; e++) {
            y.s[c][e] = __ldg(a.s + os[c][e] + 8 * (x0 % kb));
            sn[c][e] = __ldg(a.s + os[c][e] + 8 * ((x0 + 1) % kb));
        }
    int gr = x0 / kb;
    At q = at(gr);
    const uint8_t* wr = q.W + x0 % kb * S::BY;   // the copy's source (for the rows' alignment)
    for (int x = x0, k = x0 % kb, st = 0, sta = 0; x < x1; x++, k++) {
        __syncthreads();   // step x - 1 is done with its memory
        if (x + D < x1) {
            if ((x - x0) % D == 0)
                load_w();
            load_a();
        }
        cp_commit();
        cp_wait<D>();
        __syncthreads();

        y.p = sA + sta * S::SA;
        const uint8_t* p = smem + st * S::SW + wid * 16 * NP * 16 + (x - x0) % D * S::BY;
        FewStep<T, MC>::add([&](int r) { return p + r * NP * 16 + lead(wr + r * ldw); }, tab, y, lane, acc);
        sta = sta == NA - 1 ? 0 : sta + 1;
        for (int c = 0; c < MC; c++)
            for (int e = 0; e < 2; e++) {
                y.s[c][e] = sn[c][e];
                sn[c][e] = __ldg(a.s + os[c][e] + 8 * (k + 2 < kb ? k + 2 : k + 2 - kb));
            }
        if ((x - x0) % D == D - 1) {
            st ^= 1;
            wr += S::RB;
        }
        if (x + 1 < x1 && k < kb - 1)
            continue;

        // the group's last step here
        const int i0 = owner(gr * kb), i1 = owner(gr * kb + kb - 1);
        bool out = i0 == i1;
        if (!out) {
            auto part = [&](int i) { return (float4*)(ws + (size_t)(2 * i + (gr != start(i) / kb)) * FN * 8 * MC) + tid; };
            for (int c = 0; c < MC; c++)
                part(blockIdx.x)[c * FW * 32] = make_float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            __threadfence();
            __syncthreads();
            out = __syncthreads_or(tid == 0 && atomicAdd(cnt + gr, 1) == i1 - i0);
            if (out && tid == 0)
                cnt[gr] = 0;
            for (int i = i0; i <= i1 && out; i++) {   // in the blocks' order, whichever is last: the same bits in every run
#pragma unroll
                for (int c = 0; c < MC; c++) {   // (unrolled: acc stays in registers)
                    const float4 v = part(i)[c * FW * 32];
                    acc[c][0] = i == i0 ? v.x : acc[c][0] + v.x;
                    acc[c][1] = i == i0 ? v.y : acc[c][1] + v.y;
                    acc[c][2] = i == i0 ? v.z : acc[c][2] + v.z;
                    acc[c][3] = i == i0 ? v.w : acc[c][3] + v.w;
                }
            }
        }

        for (int c = 0; c < MC; c++)
            for (int e = 0; e < 4; e++) {
                const int m = 8 * c + 2 * t + (e & 1), r = g + 8 * (e >> 1);
                if (m < M && out && r < q.n)
                    q.C[(size_t)m * q.N + q.r + r] = acc[c][e];
                acc[c][e] = 0;
            }
        if (x + 1 < x1) {
            k = -1;
            q = at(++gr);
            wr = q.W;
        }
    }
}

template <int T, int MC> static void few_mc(const CuMats& ms, size_t ldw, CuAct a, int M, int K) {
    using S = FewS<T, MC>;
    static bool set[16] = {};   // per device
    int dev = 0, n = 0;
    CK(cudaGetDevice(&dev));
    if (!set[dev])
        CK(cudaFuncSetAttribute(k_few<T, MC>, cudaFuncAttributeMaxDynamicSharedMemorySize, S::SMEM));
    set[dev] = true;
    for (int i = 0; i < 4; i++)
        n += (ms.N[i] + FN - 1) / FN * (K / 256 / S::D);
    cu_launch(k_few<T, MC>, std::min(n, g_sms[dev]), FW * 32, S::SMEM, cu_default_stream, ms, ldw, a, M, K, g_ws[dev], g_cnt[dev]);
}

constexpr bool few_type(int t) {
    return t == T_Q2_K || t == T_Q4_K || t == T_Q6_K || (t >= T_IQ1_S && t <= T_IQ3_S) || t == T_IQ4_XS;
}

template <int T> static void few(const CuMats& ms, size_t ldw, CuAct a, int M, int K) {
    if constexpr (few_type(T)) {
        if (M <= 8)
            few_mc<T, 1>(ms, ldw, a, M, K);
        else if (M <= 16)
            few_mc<T, 2>(ms, ldw, a, M, K);
        else if (M <= 32)
            few_mc<T, 4>(ms, ldw, a, M, K);
        else
            few_mc<T, 8>(ms, ldw, a, M, K);
        if (!cu_recorder)
            CK(cudaGetLastError());
    }
}

// ---------------------------------------------------------------------------------------------

// split-K partials, per device (fbcu kernels run on one compute stream per device), and its SM count
constexpr size_t kWs = 32u << 20;

#define CU_TYPES(X)                                                                                                                        \
    X(T_Q1_0)                                                                                                                              \
    X(T_Q2_0)                                                                                                                              \
    X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_0) X(T_MXFP4) X(T_NVFP4) X(T_Q2_K) X(T_Q3_K) X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) X(T_TQ1_0)   \
        X(T_TQ2_0) X(T_IQ1_S) X(T_IQ1_M) X(T_IQ2_XXS) X(T_IQ2_XS) X(T_IQ2_S) X(T_IQ3_XXS) X(T_IQ3_S) X(T_IQ4_NL) X(T_IQ4_XS)

bool cu_supported(int w) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return true;
    CU_TYPES(X)
#undef X
    return false;
}

void cu_init() {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (!g_ws[dev]) {
        CK(cudaDeviceGetAttribute(&g_sms[dev], cudaDevAttrMultiProcessorCount, dev));
        CK(cudaMalloc((void**)&g_ws[dev], kWs));
        CK(cudaMalloc((void**)&g_cnt[dev], 4 << 16));
        CK(cudaMemset(g_cnt[dev], 0, 4 << 16));
    }

    CK(cudaMemcpyToSymbol(g_iq2xxs, fb::iq2xxs_grid, sizeof(fb::iq2xxs_grid)));
    CK(cudaMemcpyToSymbol(g_iq2xs, fb::iq2xs_grid, sizeof(fb::iq2xs_grid)));
    CK(cudaMemcpyToSymbol(g_iq2s, fb::iq2s_grid, sizeof(fb::iq2s_grid)));
    CK(cudaMemcpyToSymbol(g_iq1s, fb::iq1s_grid, sizeof(fb::iq1s_grid)));
    CK(cudaMemcpyToSymbol(g_iq3xxs, fb::iq3xxs_grid, sizeof(fb::iq3xxs_grid)));
    CK(cudaMemcpyToSymbol(g_iq3s, fb::iq3s_grid, sizeof(fb::iq3s_grid)));
}

__global__ void k_ksum(const float* __restrict__ P, float* __restrict__ C, size_t n, int ks) {
    const size_t i = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) * 4;
    if (i >= n)
        return;

    float4 s = *(const float4*)(P + i);
    for (int z = 1; z < ks; z++) {
        const float4 v = *(const float4*)(P + z * n + i);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }

    *(float4*)(C + i) = s;
}

int cu_fp4_parts = 2;

// a launch of k_fp4 on this device (its shared memory attribute once)
template <bool GR, int H> static void fp4_h(dim3 grid, const uint8_t* W, size_t ldw, CuAct a, float* C, int M, int N, int K, const Groups& gp) {
    static bool set[16] = {};
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (!set[dev])
        CK(cudaFuncSetAttribute(k_fp4<GR, H>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * F4S));
    set[dev] = true;
    cu_launch(k_fp4<GR, H>, grid, F4T, 2 * F4S, cu_default_stream, W, ldw, a, C, M, N, K, gp);
    if (!cu_recorder)
        CK(cudaGetLastError());
}

template <bool GR> static void fp4(dim3 grid, const uint8_t* W, size_t ldw, CuAct a, float* C, int M, int N, int K, const Groups& gp) {
    (cu_fp4_parts == 2 ? fp4_h<GR, 2> : fp4_h<GR, 1>)(grid, W, ldw, a, C, M, N, K, gp);
}

bool cu_fp4(int w, int K) {
#ifdef FB_SM120A
    if (w != T_NVFP4 || K % F4K || K > 16 * F4T || !cu_fp4_parts)   // k_quant_fp4: a thread per 16
        return false;

    static int sm[16] = {};
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (!sm[dev]) {
        int ma = 0, mi = 0;
        CK(cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev));
        CK(cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev));
        sm[dev] = 10 * ma + mi;
    }
    return sm[dev] == 120;
#else
    return false;
#endif
}

template <int T> static void quant(const float* A, int M, int K, CuAct a, int path) {
    using F = Fmt<T>;
    constexpr int AQ = F::SG < 32 ? 32 : F::SG, MG = F::MIN ? F::G : 0;
    if (path == CU_FP4)
        cu_launch(k_quant_fp4, M, K / 16, 0, cu_default_stream, A, a, K, cu_fp4_parts);
    else if (path == CU_FEW)
        cu_launch(k_quant<256, 16, true>, M * K / 256, 256, 0, cu_default_stream, A, a);
    else
        cu_launch(k_quant<AQ, MG>, M * K / 256, 256, 0, cu_default_stream, A, a);
    if (!cu_recorder)
        CK(cudaGetLastError());
}

void cu_quant(int w, const float* A, int M, int K, CuAct a, int path) {
    if (path == CU_GROUPED)
        path = cu_fp4(w, K) ? CU_FP4 : CU_AUTO;
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return quant<T>(A, M, K, a, path);
    CU_TYPES(X)
#undef X
}

bool cu_few(int w, int M, int K) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return few_type(T) && K % 512 == 0 && M <= 64 && M >= (T == T_Q4_K || T == T_Q6_K ? 1 : T == T_Q2_K || T >= T_IQ3_S ? 2 : 3);
    CU_TYPES(X)
#undef X
    return false;
}

void cu_gemm_few(int w, const CuMats& ms, size_t ldw, CuAct a, int M, int K) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return few<T>(ms, ldw, a, M, K);
    CU_TYPES(X)
#undef X
}

int cu_act(int w) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return (Fmt<T>::SG < 32 ? 32 : Fmt<T>::SG) << 8 | (Fmt<T>::MIN ? Fmt<T>::G : 0);
    CU_TYPES(X)
#undef X
    return -1;
}

// k_mma<T, GR, BMT>'s shared memory attribute on this device (once), and its blocks an SM
template <int T, bool GR, int BMT> static int mma_setup() {
    static int occ[16] = {};   // per device
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (!occ[dev]) {
        CK(cudaFuncSetAttribute(k_mma<T, GR, BMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Stage<T, BMT>::SMEM));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ[dev], k_mma<T, GR, BMT>, NT, Stage<T, BMT>::SMEM));
        occ[dev] = occ[dev] < 1 ? 1 : occ[dev];
    }
    return occ[dev];
}

template <int T, int BMT> static void mma(const uint8_t* W, size_t ldw, CuAct a, float* C, int M, int N, int K) {
    const int occ = mma_setup<T, false, BMT>();
    int dev = 0;
    CK(cudaGetDevice(&dev));

    // split K when the N x M tiles leave SMs idle (occ blocks an SM). Cost in K steps (measured: a step takes longer
    // with M; the partials' write and reduce take about 3 steps per M floats)
    constexpr int US = (Stage<T>::SK > Fmt<T>::SG ? Stage<T>::SK : Fmt<T>::SG) / BK;
    const int bxy = N / BN * ((M + BMT - 1) / BMT), nu = K / BK / US, slots = g_sms[dev] * occ;
    int ks = 1;
    double best = 1e30;
    for (int k = 1; g_ws[dev] && k <= 16 && k <= nu && (k == 1 || (size_t)k * M * N * 4 <= kWs); k++) {
        const double t = (double)((bxy * k + slots - 1) / slots) * ((nu + k - 1) / k) * US * (1 + std::min(M, BMT) / 600.0) +
                         (k > 1 ? 1 + 3e-6 * k * M * N : 0);
        if (t < best) {
            best = t;
            ks = k;
        }
    }

    cu_launch(k_mma<T, false, BMT>, dim3(N / BN, (M + BMT - 1) / BMT, ks), NT, Stage<T, BMT>::SMEM, cu_default_stream, W, ldw, a,
              ks > 1 ? g_ws[dev] : C, M, N, K, Groups{});
    if (ks > 1)
        cu_launch(k_ksum, (M * N / 4 + 255) / 256, 256, 0, cu_default_stream, g_ws[dev], C, (size_t)M * N, ks);
}

template <int T> static void launch(const uint8_t* W, size_t ldw, CuAct a, float* C, int M, int N, int K, int path) {
    if (path == CU_GEMV || (path == CU_AUTO && M <= 8) || N % BN) {   // the MMA tiles N by BN (DSF's indexer weights: 32)
        const int nb = N / 4, full = M / 8, m0 = full * 8, m = M - m0;
        if (full && N % 8 == 0)   // the passes of 8 rows in one launch
            cu_launch(k_gemv_w<T, 8>, dim3(N / 8, full), 128, 0, cu_default_stream, W, ldw, a, C, m0, N, K);
        else if (full)
            cu_launch(k_gemv<T, 8, true>, dim3(nb, full), 128, 0, cu_default_stream, W, ldw, a, C, m0, N, K);
        if (m) {   // the rest
            const CuAct am = { a.q + (size_t)m0 * K, a.s + (size_t)m0 * K / 32, a.m + (size_t)m0 * (K / Fmt<T>::G) };
            float* Cm = C + (size_t)m0 * N;
            if (m > 4 && N % 8 == 0)   // (at 4 rows the 3090 measured slower: qkv 37 -> 53 us)
                cu_launch(k_gemv_w<T, 8>, N / 8, 128, 0, cu_default_stream, W, ldw, am, Cm, m, N, K);
            else if (m <= 1)
                cu_launch(k_gemv<T, 1>, nb, 128, 0, cu_default_stream, W, ldw, am, Cm, m, N, K);
            else if (m <= 2)
                cu_launch(k_gemv<T, 2>, nb, 128, 0, cu_default_stream, W, ldw, am, Cm, m, N, K);
            else if (m <= 4)
                cu_launch(k_gemv<T, 4>, nb, 128, 0, cu_default_stream, W, ldw, am, Cm, m, N, K);
            else
                cu_launch(k_gemv<T, 8>, nb, 128, 0, cu_default_stream, W, ldw, am, Cm, m, N, K);
        }
    } else if (path == CU_FP4) {
        fp4<false>(dim3(N / F4N, (M * cu_fp4_parts + F4M - 1) / F4M), W, ldw, a, C, M, N, K, {});
    } else if (path == CU_MMA32) {
        mma<T, 32>(W, ldw, a, C, M, N, K);
    } else {
        mma<T, BM>(W, ldw, a, C, M, N, K);
    }

    if (!cu_recorder)
        CK(cudaGetLastError());
}

void cu_gemm(int w, const uint8_t* W, size_t ldw, CuAct a, float* C, int M, int N, int K, int path) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return launch<T>(W, ldw, a, C, M, N, K, path);
    CU_TYPES(X)
#undef X
}

template <int T> static void launch_multi(const CuMats& ms, size_t ldw, CuAct a, int M, int K) {
    if (M <= 8) {
        const int tot = ms.N[0] + ms.N[1] + ms.N[2] + ms.N[3];
        const int nb = (tot + 3) / 4;
        if (M <= 1)
            cu_launch(k_gemv_multi<T, 1>, nb, 128, 0, cu_default_stream, ms, ldw, a, M, K);
        else if (M <= 2)
            cu_launch(k_gemv_multi<T, 2>, nb, 128, 0, cu_default_stream, ms, ldw, a, M, K);
        else if (M <= 4)
            cu_launch(k_gemv_multi<T, 4>, nb, 128, 0, cu_default_stream, ms, ldw, a, M, K);
        else
            cu_launch(k_gemv_multi<T, 8>, nb, 128, 0, cu_default_stream, ms, ldw, a, M, K);
        if (!cu_recorder)
            CK(cudaGetLastError());
        return;
    }
    for (int i = 0; i < 4; i++)
        if (ms.N[i] > 0)
            launch<T>(ms.W[i], ldw, a, ms.C[i], M, ms.N[i], K, M <= 32 ? CU_MMA32 : CU_MMA);
}

void cu_gemv_multi(int w, const CuMats& ms, size_t ldw, CuAct a, int M, int K) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return launch_multi<T>(ms, ldw, a, M, K);
    CU_TYPES(X)
#undef X
}

template <int T> static void launch_g(const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off,
                                      const int* rows, int gmax, CuAct a, float* C, int N, int K) {
    if (N % 8 == 0)   // 2 rows a warp
        cu_launch(k_gemv_g<T, 2>, dim3(N / 8, gmax), 128, 0, cu_default_stream, W, ldw, wstride, ng, gslot, off, rows, a, C, N, K);
    else
        cu_launch(k_gemv_g<T, 1>, dim3(N / 4, gmax), 128, 0, cu_default_stream, W, ldw, wstride, ng, gslot, off, rows, a, C, N, K);
    if (!cu_recorder)
        CK(cudaGetLastError());
}

void cu_gemv_grouped(int w, const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows,
                     int gmax, CuAct a, float* C, int N, int K) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return launch_g<T>(W, ldw, wstride, ng, gslot, off, rows, gmax, a, C, N, K);
    CU_TYPES(X)
#undef X
}

template <int T, int BMT> static void mma_g(const uint8_t* W, size_t ldw, CuAct a, float* C, int N, int K, int nmax, const Groups& gp) {
    mma_setup<T, true, BMT>();
    cu_launch(k_mma<T, true, BMT>, dim3(N / BN, 1, nmax), NT, Stage<T, BMT>::SMEM, cu_default_stream, W, ldw, a, C, 0, N, K, gp);
}

template <int T> static void launch_mg(const uint8_t* W, size_t ldw, size_t wstride, const int* tiles, const int* gslot, const int* off,
                                       const int* rows, int gmax, int rmax, CuAct a, float* C, int N, int K) {
    mma_g<T, 16>(W, ldw, a, C, N, K, gmax, { tiles, tiles + 2, gslot, off, rows, wstride });
    if (rmax > 16)
        mma_g<T, 32>(W, ldw, a, C, N, K, rmax / 32 + std::min(gmax, rmax / 17), { tiles + 1, tiles + 2 + gmax, gslot, off, rows, wstride });
    if (!cu_recorder)
        CK(cudaGetLastError());
}

void cu_mma_grouped(int w, const uint8_t* W, size_t ldw, size_t wstride, const int* tiles, const int* gslot, const int* off,
                    const int* rows, int gmax, int rmax, CuAct a, float* C, int N, int K) {
    if (cu_fp4(w, K))
        return fp4<true>(dim3(N / F4N, 1, gmax + rmax * cu_fp4_parts / F4M), W, ldw, a, C, 0, N, K,
                         { tiles, tiles + 2, gslot, off, rows, wstride });
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return launch_mg<T>(W, ldw, wstride, tiles, gslot, off, rows, gmax, rmax, a, C, N, K);
    CU_TYPES(X)
#undef X
}

// one block, a thread per group. mt: tiles of mt rows, all in the first list (k_fp4's)
__global__ void k_mma_tiles(const int* ng, const int* off, int gmax, int mt, int* tiles) {
    __shared__ int n[2];
    const int g = threadIdx.x;
    if (g < 2)
        n[g] = 0;
    __syncthreads();
    if (g < *ng) {
        const int m = off[g + 1] - off[g], k = mt ? (m + mt - 1) / mt : m <= 16 ? 1 : (m + 31) / 32;
        const bool big = !mt && m > 16;
        const int p = atomicAdd(n + big, k) + (big ? gmax : 0);
        for (int i = 0; i < k; i++)
            tiles[2 + p + i] = i << 16 | g;
    }

    __syncthreads();
    if (g < 2)
        tiles[g] = n[g];
}

void cu_mma_tiles(int w, int K, const int* ng, const int* off, int gmax, int* tiles) {
    cu_launch(k_mma_tiles, 1, (gmax + 31) / 32 * 32, 0, cu_default_stream, ng, off, gmax, cu_fp4(w, K) ? F4M / cu_fp4_parts : 0, tiles);
}
