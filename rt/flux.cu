// FLUX 3 Image's kernels (rt/flux_ops.h): f32 sums; f16 q / k / v and VAE images
#include "flux_ops.h"
#include <cuda_fp16.h>

namespace {

unsigned blocks(size_t n, int b) {
    return (unsigned)((n + b - 1) / b);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ float block_sum(float v) {
    __shared__ float s[32];
    v = warp_sum(v);
    __syncthreads();
    if (!(threadIdx.x & 31))
        s[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++)
        t += s[i];
    __syncthreads();
    return t;
}

// a block per row
__global__ void __launch_bounds__(256)
    k_adaln(const float* x, const float* mod, const float* modt, int split, float* y, int r0, int n) {
    const int r = r0 + blockIdx.x;
    const float *xr = x + (size_t)r * n, *m = r < split ? modt : mod;
    float s = 0, q = 0;
    for (int i = threadIdx.x; i < n; i += 256)
        s += xr[i];
    const float mean = block_sum(s) / n;
    for (int i = threadIdx.x; i < n; i += 256)
        q += (xr[i] - mean) * (xr[i] - mean);
    const float k = rsqrtf(block_sum(q) / n + 1e-6f);
    for (int i = threadIdx.x; i < n; i += 256)
        y[(size_t)blockIdx.x * n + i] = (xr[i] - mean) * k * (1.f + m[n + i]) + m[i];
}

__global__ void k_add_gated(float* x, const float* y, const float* mod, const float* modt, int split, int r0, int n) {
    const int r = r0 + blockIdx.x;
    const float* g = mod ? (r < split ? modt : mod) + 2 * (size_t)n : nullptr;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        x[(size_t)r * n + i] += (g ? g[i] : 1.f) * y[(size_t)blockIdx.x * n + i];
}

// a block per row
__global__ void __launch_bounds__(256) k_rms_mod(const float* x, const float* w, const float* mod, float* y, int r0, int n) {
    const float* xr = x + (size_t)(r0 + blockIdx.x) * n;
    float q = 0;
    for (int i = threadIdx.x; i < n; i += 256)
        q += xr[i] * xr[i];
    const float k = rsqrtf(block_sum(q) / n + 1e-6f);
    for (int i = threadIdx.x; i < n; i += 256)
        y[(size_t)blockIdx.x * n + i] = xr[i] * k * w[i] * (1.f + mod[n + i]) + mod[i];
}

__global__ void k_situ(const float* h, int ldh, const float* g, int ldg, float* y, int n) {
    const size_t r = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float a = h[r * ldh + i], b = g[r * ldg + i];
        y[r * n + i] = 4.f * tanhf(b * 0.25f) / (1.f + expf(-b)) * 25.f * tanhf(a * 0.04f);
    }
}

__global__ void k_bias(float* x, const float* b, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        x[(size_t)blockIdx.x * n + i] += b[i];
}

__global__ void k_swiglu_halves(const float* x, float* y, int n) {
    const float* xr = x + (size_t)blockIdx.x * 2 * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[(size_t)blockIdx.x * n + i] = xr[i] / (1.f + expf(-xr[i])) * xr[n + i];
}

// a warp per head: lane l holds dims l, l + 32, l + 64, l + 96
__global__ void k_head_norm(const float* x, const float* w, const float* rot, bool half, __half* y, int rows, int heads) {
    const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x & 31;
    if (i >= rows * heads)
        return;

    const float* xr = x + (size_t)i * 128;
    __half* yr = y + (size_t)i * 128;
    float v[4] = { xr[l], xr[l + 32], xr[l + 64], xr[l + 96] };
    if (w) {
        const float k = rsqrtf(warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / 128 + 1e-6f);
        const float* t = rot + (size_t)(i / heads) * 128;
        for (int j = 0; j < 4; j++)
            v[j] *= k * w[l + 32 * j];
        if (half) {
            for (int j = 0; j < 2; j++) {
                const float c = t[2 * (l + 32 * j)], s = t[2 * (l + 32 * j) + 1], a = v[j], b = v[j + 2];
                v[j] = a * c - b * s;
                v[j + 2] = a * s + b * c;
            }
        } else {
            for (int j = 0; j < 4; j++) {
                const int p = (l + 32 * j) & ~1;
                const float c = t[p], s = t[p + 1], o = __shfl_xor_sync(0xffffffffu, v[j], 1);
                v[j] = l & 1 ? o * s + v[j] * c : v[j] * c - o * s;
            }
        }
    }
    for (int j = 0; j < 4; j++)
        yr[l + 32 * j] = __float2half(v[j]);
}

// tensor-core pieces as rt/ops.cu's: async 16-byte copies (ok = false: zeros), ldmatrix, mma m16n8k16 (f16 in, f32 sums)
__device__ __forceinline__ uint32_t sptr(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16(void* s, const void* g, bool ok = true) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sptr(s)), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N> __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sptr(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sptr(p)));
}
// c (16 x 8) += a (16 x 16, row major) b (16 x 8, column major)
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t h2u(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*)&h;
}

// flash attention as rt/ops.cu's k_vis_attn: a block per 64 queries of a head, a warp per 16 of them, tiles of 64 keys and
// values in shared memory (rows of AL halves: conflict-free ldmatrix), the next tile loading meanwhile
constexpr int AQ = 64, AK = 64, HD = 128, AL = 136, NC = HD / 8;

template <bool CAUSAL> __global__ void __launch_bounds__(128)
    k_attn128(const __half* q, const __half* k, const __half* v, float* out, int r0, int r1, int n, int heads, int kvh) {
    __shared__ __align__(16) __half Ks[AK * AL], Vs[AK * AL];   // Vs holds the queries first
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, h = blockIdx.y, hk = h / (heads / kvh), q0 = r0 + blockIdx.x * AQ;
    const int g = lane >> 2, t = lane & 3;
    auto load = [&](__half* s, const __half* x, int first, int rows, int w) {   // 64 rows of the head
        for (int i = tid; i < 64 * NC; i += 128) {
            const int r = i / NC, c = (i % NC) * 8;
            cp16(s + r * AL + c, x + (size_t)min(first + r, rows - 1) * w + c);
        }
    };

    q += h * HD;
    k += hk * HD;
    v += hk * HD;
    load(Vs, q, q0, r1, heads * HD);
    cp_commit();
    load(Ks, k, 0, n, kvh * HD);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    uint32_t qf[8][4];   // the warp's 16 queries
#pragma unroll
    for (int i = 0; i < 8; i++)
        ldsm4(qf[i], Vs + (wid * 16 + (lane & 15)) * AL + i * 16 + (lane >> 4) * 8);
    __syncthreads();
    load(Vs, v, 0, n, kvh * HD);
    cp_commit();
    const float sc = rsqrtf((float)HD) * 1.44269504f;                  // and log2 e, for exp2f
    float o[NC][4] = {}, mx[2] = { -1e30f, -1e30f }, l[2] = { 0, 0 };   // rows g and g + 8
    const __half* kp = Ks + ((lane >> 4) * 8 + (lane & 7)) * AL + ((lane >> 3) & 1) * 8;
    const __half* vp = Vs + ((lane & 7) + ((lane >> 3) & 1) * 8) * AL + (lane >> 4) * 8;
    const int last = CAUSAL ? min(n, q0 + AQ) : n;   // keys past the block's last query are no query's
    for (int j0 = 0; j0 < last; j0 += AK) {
        cp_wait<1>();   // this tile's keys
        __syncthreads();
        float s[8][4] = {};
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                uint32_t r[4];
                ldsm4(r, kp + j * 8 * AL + i * 16);
                mma(s[j], qf[i], r);
                mma(s[j + 1], qf[i], r + 2);
            }

        __syncthreads();
        if (j0 + AK < last)
            load(Ks, k, j0 + AK, n, kvh * HD);
        cp_commit();
        float m2[2] = { mx[0], mx[1] };
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int key = j0 + j * 8 + 2 * t + (e & 1);
                const bool on = key < n && (!CAUSAL || key <= q0 + wid * 16 + g + (e >> 1) * 8);
                s[j][e] = on ? s[j][e] * sc : -1e30f;
                m2[e >> 1] = fmaxf(m2[e >> 1], s[j][e]);
            }
        float cf[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            m2[r] = fmaxf(m2[r], __shfl_xor_sync(~0u, m2[r], 1));
            m2[r] = fmaxf(m2[r], __shfl_xor_sync(~0u, m2[r], 2));
            cf[r] = exp2f(mx[r] - m2[r]);
            mx[r] = m2[r];
            l[r] *= cf[r];
        }

        uint32_t pf[4][4];   // P as the A operand: key tiles 2k and 2k + 1 make k16 step k
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float p0 = exp2f(s[j][0] - mx[0]), p1 = exp2f(s[j][1] - mx[0]);
            const float p2 = exp2f(s[j][2] - mx[1]), p3 = exp2f(s[j][3] - mx[1]);
            l[0] += p0 + p1;
            l[1] += p2 + p3;
            pf[j >> 1][(j & 1) * 2] = h2u(p0, p1);
            pf[j >> 1][(j & 1) * 2 + 1] = h2u(p2, p3);
        }
#pragma unroll
        for (int d = 0; d < NC; d++) {
            o[d][0] *= cf[0];
            o[d][1] *= cf[0];
            o[d][2] *= cf[1];
            o[d][3] *= cf[1];
        }

        cp_wait<1>();   // this tile's values
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int d = 0; d < NC; d += 2) {
                uint32_t r[4];
                ldsm4t(r, vp + i * 16 * AL + d * 8);
                mma(o[d], pf[i], r);
                mma(o[d + 1], pf[i], r + 2);
            }

        __syncthreads();
        if (j0 + AK < last)
            load(Vs, v, j0 + AK, n, kvh * HD);
        cp_commit();
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] += __shfl_xor_sync(~0u, l[r], 1);
        l[r] += __shfl_xor_sync(~0u, l[r], 2);
        l[r] = 1.f / l[r];
        const int row = q0 + wid * 16 + g + r * 8;
        if (row >= r1)
            continue;

        float* orow = out + ((size_t)(row - r0) * heads + h) * HD + 2 * t;
#pragma unroll
        for (int d = 0; d < NC; d++)
            *(float2*)(orow + d * 8) = make_float2(o[d][2 * r] * l[r], o[d][2 * r + 1] * l[r]);
    }
}

__global__ void k_axpy(float* x, const float* y, float a, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        x[i] += a * y[i];
}

// a block per latent token's 2 x 2 pixels: channel 4 c + 2 dy + dx of the token is channel c of pixel (dy, dx)
__global__ void k_unpatch(const float* x, const float* mean, const float* sd, __half* y, int w) {
    const int t = blockIdx.x, i = threadIdx.x, py = t / (w / 2) * 2 + (i >> 1 & 1), px = t % (w / 2) * 2 + (i & 1);
    y[((size_t)py * w + px) * 32 + i / 4] = __float2half(x[(size_t)t * 128 + i] * sd[i] + mean[i]);
}

// the convolution as a GEMM over each pixel's neighborhood, as rt/ops.cu's k_hgemm: a block of 4 warps per 64 pixels x 64
// channels, HST stages of 32 k (32 channels of one neighbor) in shared memory
constexpr int HB = 64, HBK = 32, HST = 3;

template <int KS, bool ADD> __global__ void __launch_bounds__(128)
    k_conv(const __half* X, const __half* W, const float* bias, __half* Y, int p0, int p1, int h, int w, int ci, int co, int up) {
    __shared__ __align__(16) __half As[HST * HB * HBK], Bs[HST * HB * HBK];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, wm = wid >> 1, wn = wid & 1;
    const int m0 = p0 + blockIdx.y * HB, n0 = blockIdx.x * HB, K = KS * KS * ci, KT = K / HBK;
    int py[2], px[2];   // the pixels whose neighborhoods this thread copies
    for (int j = 0; j < 2; j++) {
        const int p = min(m0 + (tid + j * 128 >> 2), p1 - 1);
        py[j] = p / w;
        px[j] = p % w;
    }

    auto load = [&](int s, int kt) {
        const int k0 = kt * HBK, tap = k0 / ci, c0 = k0 - tap * ci, dy = tap / KS - KS / 2, dx = tap % KS - KS / 2;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int i = tid + j * 128, r = i >> 2, c = i & 3, o = (s * HB + r) * HBK + ((c ^ (r >> 1 & 3)) << 3);
            const int y = py[j] + dy, x = px[j] + dx;
            const bool in = y >= 0 && y < h && x >= 0 && x < w;
            cp16(As + o, X + (in ? ((size_t)(y >> up) * (w >> up) + (x >> up)) * ci + c0 + c * 8 : 0), in);
            cp16(Bs + o, W + (size_t)(n0 + r) * K + k0 + c * 8);
        }
    };

    float acc[2][4][4] = {};   // the warp's 2 m16 x 4 n8 tiles
    for (int s = 0; s < HST - 1; s++) {
        if (s < KT)
            load(s, s);
        cp_commit();
    }

    const int sa = (lane & 15) >> 1 & 3, sb = (lane & 7) >> 1 & 3;   // the rows' swizzles
    for (int kt = 0; kt < KT; kt++) {
        cp_wait<HST - 2>();
        __syncthreads();
        if (kt + HST - 1 < KT)
            load((kt + HST - 1) % HST, kt + HST - 1);
        cp_commit();
        const __half* a = As + ((kt % HST) * HB + wm * 32 + (lane & 15)) * HBK;
        const __half* b = Bs + ((kt % HST) * HB + wn * 32 + (lane >> 4) * 8 + (lane & 7)) * HBK;
#pragma unroll
        for (int kk = 0; kk < HBK; kk += 16) {
            uint32_t af[2][4], bf[4][2];
#pragma unroll
            for (int i = 0; i < 2; i++)
                ldsm4(af[i], a + i * 16 * HBK + ((kk / 8 + (lane >> 4)) ^ sa) * 8);
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                uint32_t r[4];
                ldsm4(r, b + j * 8 * HBK + ((kk / 8 + ((lane >> 3) & 1)) ^ sb) * 8);
                bf[j][0] = r[0];
                bf[j][1] = r[1];
                bf[j + 1][0] = r[2];
                bf[j + 1][1] = r[3];
            }
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 4; j++)
                    mma(acc[i][j], af[i], bf[j]);
        }
    }

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int c = n0 + wn * 32 + j * 8 + 2 * t;
            const float b0 = bias[c], b1 = bias[c + 1];
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int r = m0 + wm * 32 + i * 16 + g + hh * 8;
                if (r >= p1)
                    continue;

                float v0 = acc[i][j][2 * hh] + b0, v1 = acc[i][j][2 * hh + 1] + b1;
                __half2* y = (__half2*)(Y + (size_t)r * co + c);
                if (ADD) {
                    const float2 x = __half22float2(*y);
                    v0 += x.x;
                    v1 += x.y;
                }
                *y = __floats2half2_rn(v0, v1);
            }
        }
}

// the groups' sums and sums of squares over 1024 pixels a block
__global__ void __launch_bounds__(128) k_gn_part(const __half* X, size_t n, int c, float* part) {
    __shared__ float s[64];
    if (threadIdx.x < 64)
        s[threadIdx.x] = 0;
    __syncthreads();
    const size_t p0 = blockIdx.x * (size_t)1024;
    const int np = (int)min((size_t)1024, n - p0);
    for (int i = threadIdx.x; i < c; i += 128) {
        float a = 0, q = 0;
        for (int p = 0; p < np; p++) {
            const float v = __half2float(X[(p0 + p) * c + i]);
            a += v;
            q += v * v;
        }
        atomicAdd(&s[i / (c / 32)], a);
        atomicAdd(&s[32 + i / (c / 32)], q);
    }
    __syncthreads();
    if (threadIdx.x < 64)
        part[(size_t)blockIdx.x * 64 + threadIdx.x] = s[threadIdx.x];
}

__global__ void __launch_bounds__(512) k_gn_stat(const float* part, int np, double count, float* stat) {
    __shared__ double s[64 * 8];
    const int e = threadIdx.x % 64;
    double v = 0;
    for (int p = threadIdx.x / 64; p < np; p += 8)
        v += part[(size_t)p * 64 + e];
    s[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        double a = 0, q = 0;
        for (int j = 0; j < 8; j++) {
            a += s[j * 64 + e];
            q += s[j * 64 + e + 32];
        }
        a /= count;
        stat[2 * e] = (float)a;
        stat[2 * e + 1] = (float)(1 / sqrt(q / count - a * a + 1e-6));
    }
}

__global__ void k_gn(const __half* X, __half* Y, const float* stat, const float* w, const float* b, size_t n, int c, bool silu) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    const int ch = (int)(i % c), g = ch / (c / 32);
    float v = (__half2float(X[i]) - stat[2 * g]) * stat[2 * g + 1] * w[ch] + b[ch];
    if (silu)
        v /= 1.f + expf(-v);
    Y[i] = __float2half(v);
}

// a block per row
__global__ void __launch_bounds__(256) k_softmax_rows(const float* s, __half* p, float* sum, int n, int np, float scale) {
    const float* sr = s + (size_t)blockIdx.x * np;
    __half* pr = p + (size_t)blockIdx.x * np;
    __shared__ float top[8];
    float m = -1e30f;
    for (int i = threadIdx.x; i < n; i += 256)
        m = fmaxf(m, sr[i]);
    for (int o = 16; o; o >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (!(threadIdx.x & 31))
        top[threadIdx.x >> 5] = m;
    __syncthreads();
    for (int i = 0; i < 8; i++)
        m = fmaxf(m, top[i]);
    float a = 0;
    for (int i = threadIdx.x; i < np; i += 256) {
        const float v = i < n ? expf((sr[i] - m) * scale) : 0.f;
        a += v;
        pr[i] = __float2half(v);
    }
    a = block_sum(a);
    if (!threadIdx.x)
        sum[blockIdx.x] = a;
}

__global__ void k_transpose(const __half* x, __half* y, int n, int c) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < (size_t)n * c)
        y[i % c * n + i / c] = x[i];
}

__global__ void k_div_rows(const float* x, const float* sum, __half* y, int c) {
    const float k = 1.f / sum[blockIdx.x];
    for (int i = threadIdx.x; i < c; i += blockDim.x)
        y[(size_t)blockIdx.x * c + i] = __float2half(x[(size_t)blockIdx.x * c + i] * k);
}

__global__ void k_rgb(const __half* x, int c, uint8_t* y, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n * 3)
        y[i] = (uint8_t)(__saturatef(__half2float(x[i / 3 * c + i % 3]) * 0.5f + 0.5f) * 255.f + 0.5f);
}

}

void op_adaln(const float* x, const float* mod, const float* modt, int split, float* y, int r0, int r1, int n, cudaStream_t st) {
    k_adaln<<<r1 - r0, 256, 0, st>>>(x, mod, modt, split, y, r0, n);
}

void op_add_gated(float* x, const float* y, const float* mod, const float* modt, int split, int r0, int r1, int n, cudaStream_t st) {
    k_add_gated<<<r1 - r0, 256, 0, st>>>(x, y, mod, modt, split, r0, n);
}

void op_swiglu_halves(const float* x, float* y, int rows, int n, cudaStream_t st) {
    k_swiglu_halves<<<rows, 256, 0, st>>>(x, y, n);
}

void op_rms_mod(const float* x, const float* w, const float* mod, float* y, int r0, int r1, int n, cudaStream_t st) {
    k_rms_mod<<<r1 - r0, 256, 0, st>>>(x, w, mod, y, r0, n);
}

void op_situ(const float* h, int ldh, const float* g, int ldg, float* y, int rows, int n, cudaStream_t st) {
    k_situ<<<rows, 256, 0, st>>>(h, ldh, g, ldg, y, n);
}

void op_bias(float* x, const float* b, int rows, int n, cudaStream_t st) {
    k_bias<<<rows, 256, 0, st>>>(x, b, n);
}

void op_head_norm(const float* x, const float* w, const float* rot, bool half, void* y, int rows, int heads, cudaStream_t st) {
    k_head_norm<<<blocks((size_t)rows * heads, 8), 256, 0, st>>>(x, w, rot, half, (__half*)y, rows, heads);
}

void op_attn128(const void* q, const void* k, const void* v, float* out, int r0, int r1, int n, int heads, int kvh, bool causal,
                cudaStream_t st) {
    const dim3 grid(blocks(r1 - r0, AQ), heads);
    const __half *a = (const __half*)q, *b = (const __half*)k, *c = (const __half*)v;
    if (causal)
        k_attn128<true><<<grid, 128, 0, st>>>(a, b, c, out, r0, r1, n, heads, kvh);
    else
        k_attn128<false><<<grid, 128, 0, st>>>(a, b, c, out, r0, r1, n, heads, kvh);
}

void op_axpy(float* x, const float* y, float a, size_t n, cudaStream_t st) {
    k_axpy<<<blocks(n, 256), 256, 0, st>>>(x, y, a, n);
}

void op_unpatch(const float* x, const float* mean, const float* sd, void* y, int h, int w, cudaStream_t st) {
    k_unpatch<<<h / 2 * (w / 2), 128, 0, st>>>(x, mean, sd, (__half*)y, w);
}

void op_conv(const void* X, const void* W, const float* b, void* Y, int y0, int y1, int h, int w, int ci, int co, int ks, bool up, bool add,
             cudaStream_t st) {
    const dim3 grid(co / HB, blocks((size_t)(y1 - y0) * w, HB));
    const __half *x = (const __half*)X, *k = (const __half*)W;
    __half* y = (__half*)Y;
    if (ks == 1 && add)
        k_conv<1, true><<<grid, 128, 0, st>>>(x, k, b, y, y0 * w, y1 * w, h, w, ci, co, up);
    else if (ks == 1)
        k_conv<1, false><<<grid, 128, 0, st>>>(x, k, b, y, y0 * w, y1 * w, h, w, ci, co, up);
    else if (add)
        k_conv<3, true><<<grid, 128, 0, st>>>(x, k, b, y, y0 * w, y1 * w, h, w, ci, co, up);
    else
        k_conv<3, false><<<grid, 128, 0, st>>>(x, k, b, y, y0 * w, y1 * w, h, w, ci, co, up);
}

void op_gn_stat(const void* X, size_t n, int c, float* part, float* stat, cudaStream_t st) {
    const int np = (int)blocks(n, 1024);
    k_gn_part<<<np, 128, 0, st>>>((const __half*)X, n, c, part);
    k_gn_stat<<<1, 512, 0, st>>>(part, np, (double)n * (c / 32), stat);
}

void op_gn(const void* X, void* Y, const float* stat, const float* w, const float* b, size_t n, int c, bool silu, cudaStream_t st) {
    k_gn<<<blocks(n, 256), 256, 0, st>>>((const __half*)X, (__half*)Y, stat, w, b, n, c, silu);
}

void op_softmax_rows(const float* s, void* p, float* sum, int rows, int n, int np, float scale, cudaStream_t st) {
    k_softmax_rows<<<rows, 256, 0, st>>>(s, (__half*)p, sum, n, np, scale);
}

void op_transpose(const void* x, void* y, int n, int c, cudaStream_t st) {
    k_transpose<<<blocks((size_t)n * c, 256), 256, 0, st>>>((const __half*)x, (__half*)y, n, c);
}

void op_div_rows(const float* x, const float* sum, void* y, int rows, int c, cudaStream_t st) {
    k_div_rows<<<rows, 256, 0, st>>>(x, sum, (__half*)y, c);
}

void op_rgb(const void* x, int c, uint8_t* y, size_t n, cudaStream_t st) {
    k_rgb<<<blocks(n * 3, 256), 256, 0, st>>>((const __half*)x, c, y, n);
}
