// GPU ops for the QFN dense path. Straightforward kernels: correctness first, tuned later.
#include "ops.h"
#include "../cuda/launch.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cfloat>
#include "../model/qwen-3.8-flash-next.h"
#include "../model/qwen-4-35b-a3b.h"

// The shaped ops (ops.h) take their model's shape struct S; the rest are the same for every QFN-architecture model.
constexpr int GK = 16, GD = 128;   // GDN k heads, head size
constexpr int AD = 256;            // attention head size

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + __expf(-x));
}

// a score to select by: NaN and -inf rank as the lowest finite float, so a row of NaN (an overflow upstream) still picks
// real, distinct indices instead of a sentinel past the arrays (as rt/dsf.cu's)
__device__ __forceinline__ float rankable(float x) {
    return fmaxf(x, -FLT_MAX);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// the sum over the block, in every thread
__device__ float block_sum(float v) {
    __shared__ float s[32];
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (!l)
        s[w] = v;
    __syncthreads();
    v = threadIdx.x < nw ? s[threadIdx.x] : 0.f;
    if (!w)
        v = warp_sum(v);
    if (!threadIdx.x)
        s[0] = v;
    __syncthreads();
    v = s[0];
    __syncthreads();
    return v;
}

static unsigned blocks(size_t n, int b) {
    return (unsigned)((n + b - 1) / b);
}

// ---- RMSNorm

__global__ void k_rms(const float* x, int ldx, float* y, int ldy, const float* w, int wmod, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * ldx;
    float* yr = y + (size_t)blockIdx.x * ldy;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / n + eps);
    const float* wr = w ? w + (size_t)(blockIdx.x % wmod) * n : nullptr;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        yr[i] = xr[i] * r * (wr ? wr[i] : 1.f);
}

// 16-byte rows: float4 loads, n / 4 threads up to 1024 (a single 5120 row is latency bound)
__global__ void k_rms4(const float* x, int ldx, float* y, int ldy, const float* w, int wmod, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * ldx;
    float* yr = y + (size_t)blockIdx.x * ldy;
    float ss = 0;
    for (int i = 4 * threadIdx.x; i < n; i += 4 * blockDim.x) {
        const float4 v = *(const float4*)(xr + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    const float r = rsqrtf(block_sum(ss) / n + eps);
    const float* wr = w ? w + (size_t)(blockIdx.x % wmod) * n : nullptr;
    for (int i = 4 * threadIdx.x; i < n; i += 4 * blockDim.x) {
        const float4 v = *(const float4*)(xr + i), g = wr ? *(const float4*)(wr + i) : make_float4(1.f, 1.f, 1.f, 1.f);
        *(float4*)(yr + i) = make_float4(v.x * r * g.x, v.y * r * g.y, v.z * r * g.z, v.w * r * g.w);
    }
}

// k_rms4 with the GDN output gate: y = rms(x) w * sigm(z), z rows of ldy as y (op_rms then op_sigmul, one launch)
__global__ void k_rms4_gate(const float* x, int ldx, float* y, int ldy, const float* w, int n, float eps, const float* z) {
    const float* xr = x + (size_t)blockIdx.x * ldx;
    float* yr = y + (size_t)blockIdx.x * ldy;
    const float* zr = z + (size_t)blockIdx.x * ldy;
    float ss = 0;
    for (int i = 4 * threadIdx.x; i < n; i += 4 * blockDim.x) {
        const float4 v = *(const float4*)(xr + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    const float r = rsqrtf(block_sum(ss) / n + eps);
    for (int i = 4 * threadIdx.x; i < n; i += 4 * blockDim.x) {
        const float4 v = *(const float4*)(xr + i), g = *(const float4*)(w + i), q = *(const float4*)(zr + i);
        float4 o = make_float4(v.x * r * g.x, v.y * r * g.y, v.z * r * g.z, v.w * r * g.w);
        o.x *= sigm(q.x);
        o.y *= sigm(q.y);
        o.z *= sigm(q.z);
        o.w *= sigm(q.w);
        *(float4*)(yr + i) = o;
    }
}

void op_rms_gate(const float* x, int ldx, float* y, int ldy, const float* w, int rows, int n, float eps, const float* z, cudaStream_t st) {
    if ((n | ldx | ldy) % 4 == 0 && n / 4 <= 1024 && (((uintptr_t)x | (uintptr_t)y | (uintptr_t)w | (uintptr_t)z) & 15) == 0) {
        cu_launch(k_rms4_gate, rows, (n / 4 + 31) / 32 * 32, 0, st, x, ldx, y, ldy, w, n, eps, z);
        return;
    }

    op_rms(x, ldx, y, ldy, w, 1, rows, n, eps, st);
    op_sigmul(y, z, (size_t)rows * ldy, st);
}

void op_rms(const float* x, int ldx, float* y, int ldy, const float* w, int wmod, int rows, int n, float eps, cudaStream_t st) {
    if ((n | ldx | ldy) % 4 == 0 && (((uintptr_t)x | (uintptr_t)y | (uintptr_t)w) & 15) == 0) {
        int th = n / 4;
        while (th > 1024)
            th = (th + 1) / 2;
        cu_launch(k_rms4, rows, (th + 31) / 32 * 32, 0, st, x, ldx, y, ldy, w, wmod, n, eps);
    } else {
        cu_launch(k_rms, rows, n >= 1024 ? 256 : 128, 0, st, x, ldx, y, ldy, w, wmod, n, eps);
    }
}

// ---- float-weight GEMV / GEMM

// weight element i in format WT: 0 f32, 1 f16, 2 bf16
template <int WT> __device__ __forceinline__ float ldw(const void* W, size_t i) {
    return WT == 0 ? ((const float*)W)[i] : WT == 1 ? __half2float(((const __half*)W)[i]) : __bfloat162float(((const __nv_bfloat16*)W)[i]);
}

// one warp per output row, 8 token rows per pass
template <int WT> __global__ void k_gemvf(const void* W, const float* X, float* Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (n >= N)
        return;

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mm = min(8, M - m0);
        float acc[8] = {};
        for (int k = l; k < K; k += 32) {
            const float w = ldw<WT>(W, (size_t)n * K + k);
#pragma unroll
            for (int m = 0; m < 8; m++)
                if (m < mm)
                    acc[m] += w * X[(size_t)(m0 + m) * K + k];
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            const float v = warp_sum(acc[m]);
            if (!l && m < mm)
                Y[(size_t)(m0 + m) * N + n] = v;
        }
    }
}

__device__ float g_part[1 << 21];   // split-K partial sums [split][M][N] (one compute stream per GPU: no sharing)

__global__ void k_sum_parts(float* Y, int S, int MN) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN)
        return;

    float s = 0;
    for (int z = 0; z < S; z++)
        s += g_part[(size_t)z * MN + i];
    Y[i] = s;
}

__device__ unsigned g_cnt[4096];   // split GEMV: blocks of each output tile done (the last one adds the partials)

// long rows: a block of 256 spans its K range for 4 rows x 8 tokens; with gridDim.z > 1 the K range is split, the
// partial sums go to g_part, and the tile's last block to finish adds them up
template <int WT> __global__ void __launch_bounds__(256) k_gemvf_k(const void* W, const float* X, float* Y, int M, int N, int K, int kc) {
    constexpr int RN = 4;
    __shared__ float red[8][RN * 8];
    const int n0 = blockIdx.x * RN, m0 = blockIdx.y * 8, mm = min(8, M - m0), lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int k0 = blockIdx.z * kc, k1 = min(K, k0 + kc);
    float acc[RN][8] = {};
    for (int k = k0 + threadIdx.x; k < k1; k += 256) {
        float x[8];
#pragma unroll
        for (int m = 0; m < 8; m++)
            x[m] = m < mm ? X[(size_t)(m0 + m) * K + k] : 0.f;
#pragma unroll
        for (int r = 0; r < RN; r++) {
            const float w = n0 + r < N ? ldw<WT>(W, (size_t)(n0 + r) * K + k) : 0.f;
#pragma unroll
            for (int m = 0; m < 8; m++)
                acc[r][m] += w * x[m];
        }
    }

    // the block's sums: per warp, then over the warps
#pragma unroll
    for (int r = 0; r < RN; r++) {
#pragma unroll
        for (int m = 0; m < 8; m++) {
            const float v = warp_sum(acc[r][m]);
            if (!lane)
                red[wid][r * 8 + m] = v;
        }
    }

    __syncthreads();
    if (threadIdx.x < RN * 8) {
        const int r = threadIdx.x / 8, m = threadIdx.x % 8;
        float s = 0;
        for (int w = 0; w < 8; w++)
            s += red[w][threadIdx.x];
        if (n0 + r < N && m < mm)
            (gridDim.z > 1 ? g_part + (size_t)blockIdx.z * M * N : Y)[(size_t)(m0 + m) * N + n0 + r] = s;
    }

    if (gridDim.z == 1)
        return;

    // split K: the tile's last block adds the partials
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) {
        const int tile = blockIdx.y * gridDim.x + blockIdx.x;
        last = atomicAdd(&g_cnt[tile], 1u) == gridDim.z - 1;
        if (last)
            g_cnt[tile] = 0;
    }

    __syncthreads();
    if (last && threadIdx.x < RN * 8) {
        const int r = threadIdx.x / 8, m = threadIdx.x % 8;
        if (n0 + r >= N || m >= mm)
            return;

        const size_t o = (size_t)(m0 + m) * N + n0 + r;
        float s = 0;
        for (int z = 0; z < (int)gridDim.z; z++)
            s += __ldcg(g_part + (size_t)z * M * N + o);
        Y[o] = s;
    }
}

// prefill-sized GEMM on the tensor cores: Y = X W^T with X f32 as two TF32 terms (hi + lo: about f32 accuracy) and W
// f16 / bf16 (exact in TF32) or f32 (two terms as well). Block tile 64 x 64, K steps of 32, 4 warps of 32 x 32;
// gridDim.z > 1 splits K (g_part). H matrices, each with its own K of a row's inputs and N of its outputs. ADD: Y += X W^T
using namespace nvcuda;

template <int WT, bool ADD> __global__ void __launch_bounds__(128) k_gemm_tc(const void* Wp, const float* Xp, float* Yp, int M, int N, int K, int H, int kc) {
    constexpr int BM = 64, BN = 64, BK = 32, LD = BK + 4, LC = BN + 4;
    __shared__ __align__(32) float tile[(BM + BN) * LD];
    float *As = tile, *Bs = tile + BM * LD, *Cs = tile;   // the epilogue reuses the input tiles after the final barrier
    const int nb = gridDim.x / H, h = blockIdx.x / nb;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x % nb * BN, wid = threadIdx.x >> 5, wm = wid >> 1, wn = wid & 1;
    const int k0 = blockIdx.z * kc, k1 = min(K, k0 + kc);
    const void* W = (const char*)Wp + (size_t)h * N * K * (WT ? 2 : 4);
    const float* X = Xp + (size_t)h * K;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> c[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            wmma::fill_fragment(c[i][j], 0.f);
    for (int kb = k0; kb < k1; kb += BK) {
        for (int i = threadIdx.x; i < BM * BK / 4; i += 128) {   // X tile, float4s
            const int r = i / (BK / 4), c4 = i % (BK / 4);
            const float4 v = m0 + r < M ? *(const float4*)(X + (size_t)(m0 + r) * K * H + kb + c4 * 4) : make_float4(0, 0, 0, 0);
            float* d = As + r * LD + c4 * 4;
            d[0] = v.x;
            d[1] = v.y;
            d[2] = v.z;
            d[3] = v.w;
        }

        for (int i = threadIdx.x; WT == 0 && i < BN * BK / 4; i += 128) {   // W tile, float4s
            const int r = i / (BK / 4), c4 = i % (BK / 4);
            const float4 v = n0 + r < N ? *(const float4*)((const float*)W + (size_t)(n0 + r) * K + kb + c4 * 4) : make_float4(0, 0, 0, 0);
            float* d = Bs + r * LD + c4 * 4;
            d[0] = v.x;
            d[1] = v.y;
            d[2] = v.z;
            d[3] = v.w;
        }

        for (int i = threadIdx.x; WT && i < BN * BK / 8; i += 128) {   // or 8 halves at a time
            const int r = i / (BK / 8), c8 = i % (BK / 8);
            const uint4 v = n0 + r < N ? *(const uint4*)((const uint16_t*)W + (size_t)(n0 + r) * K + kb + c8 * 8) : make_uint4(0, 0, 0, 0);
            const uint32_t w4[4] = { v.x, v.y, v.z, v.w };
            float* d = Bs + r * LD + c8 * 8;
            for (int e = 0; e < 4; e++) {
                if (WT == 2) {
                    d[2 * e] = __uint_as_float(w4[e] << 16);
                    d[2 * e + 1] = __uint_as_float(w4[e] & 0xffff0000u);
                } else {
                    const float2 f = __half22float2(*(const __half2*)&w4[e]);
                    d[2 * e] = f.x;
                    d[2 * e + 1] = f.y;
                }
            }
        }

        __syncthreads();
        for (int kk = 0; kk < BK; kk += 8) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> ah[2], al[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b[2], bl[2];
            for (int i = 0; i < 2; i++) {
                wmma::load_matrix_sync(ah[i], As + (wm * 32 + i * 16) * LD + kk, LD);
                for (int t = 0; t < ah[i].num_elements; t++) {
                    const float v = ah[i].x[t], hi = wmma::__float_to_tf32(v);
                    ah[i].x[t] = hi;
                    al[i].x[t] = wmma::__float_to_tf32(v - hi);
                }
            }

            for (int j = 0; j < 2; j++) {
                wmma::load_matrix_sync(b[j], Bs + (wn * 32 + j * 16) * LD + kk, LD);
                for (int t = 0; t < b[j].num_elements; t++) {
                    const float v = b[j].x[t], hi = wmma::__float_to_tf32(v);
                    b[j].x[t] = hi;
                    if (WT == 0)
                        bl[j].x[t] = wmma::__float_to_tf32(v - hi);
                }
            }

            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 2; j++) {
                    if (WT == 0)
                        wmma::mma_sync(c[i][j], ah[i], bl[j], c[i][j]);
                    wmma::mma_sync(c[i][j], al[i], b[j], c[i][j]);
                    wmma::mma_sync(c[i][j], ah[i], b[j], c[i][j]);
                }
            }
        }

        __syncthreads();
    }

    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(Cs + (wm * 32 + i * 16) * LC + wn * 32 + j * 16, c[i][j], LC, wmma::mem_row_major);
    __syncthreads();
    float* out = (gridDim.z > 1 ? g_part + (size_t)blockIdx.z * M * N * H : Yp) + (size_t)h * N;
    for (int i = threadIdx.x; i < BM * BN; i += 128) {
        const int r = i / BN, cc = i % BN;
        if (m0 + r < M && n0 + cc < N) {
            float& y = out[(size_t)(m0 + r) * N * H + n0 + cc];
            y = ADD ? y + Cs[r * LC + cc] : Cs[r * LC + cc];
        }
    }
}

// K split so that about most blocks run, each still over >= unit of K, the partials within g_part
static int ksplit(int nb, int unit, int M, int N, int K, int most = 256) {
    int S = 1;
    while (S * 2 * unit <= K && nb * S < most)
        S *= 2;
    while (S > 1 && (size_t)S * M * N > (1u << 21))
        S /= 2;
    return S;
}

template <int WT> static void gemmf(const void* W, const float* X, float* Y, int M, int N, int K, int H, cudaStream_t st) {
    const int nb = (int)(H * blocks(N, 64) * blocks(M, 64));
    const int S = ksplit(nb, 128, M, H * N, K, H > 1 ? 1024 : 256), kc = (K / S + 31) / 32 * 32;
    cu_launch(k_gemm_tc<WT, false>, dim3(H * blocks(N, 64), blocks(M, 64), S), 128, 0, st, W, X, Y, M, N, K, H, kc);
    if (S > 1)
        cu_launch(k_sum_parts, blocks((size_t)M * H * N, 256), 256, 0, st, Y, S, M * H * N);
}

void op_gemmf(const void* W, int wt, const float* X, float* Y, int M, int N, int K, int H, cudaStream_t st) {
    (wt == 0 ? gemmf<0> : wt == 1 ? gemmf<1> : gemmf<2>)(W, X, Y, M, N, K, H, st);
}

void op_gemmb_add(const void* W, const float* X, float* Y, int M, int N, int K, cudaStream_t st) {
    cu_launch(k_gemm_tc<2, true>, dim3(blocks(N, 64), blocks(M, 64)), 128, 0, st, W, X, Y, M, N, K, 1, K);
}

template <int WT> static void gemvf(const void* W, const float* Xp, float* Y, int M, int N, int K, int unit, cudaStream_t st) {
    if (!unit && M >= 64 && N % 64 == 0 && K % 32 == 0) {   // below 64 rows the GEMV is faster (router at 32: 37 vs 11 us)
        gemmf<WT>(W, Xp, Y, M, N, K, 1, st);
    } else if (K >= (unit ? 1024 : 2048)) {
        const int nt = (int)(blocks(N, 4) * blocks(M, 8)), S = nt > 4096 ? 1 : unit ? ksplit(nt, unit, M, N, K, 2048) : M <= 8 ? ksplit(nt, 1024, M, N, K) : 1,
                  kc = (K / S + 255) / 256 * 256;
        cu_launch(k_gemvf_k<WT>, dim3(blocks(N, 4), blocks(M, 8), S), 256, 0, st, W, Xp, Y, M, N, K, kc);
    } else {
        cu_launch(k_gemvf<WT>, blocks(N, 8), 256, 0, st, W, Xp, Y, M, N, K);
    }
}

void op_gemvf(const void* W, int wt, const float* X, float* Y, int M, int N, int K, cudaStream_t st, int unit) {
    (wt == 0 ? gemvf<0> : wt == 1 ? gemvf<1> : gemvf<2>)(W, X, Y, M, N, K, unit, st);
}

// decode-sized bf16 GEMV (M <= MT rows): groups of G threads, each group RN output rows, 16-byte weight loads, U loads
// per row in flight. Rows [0, N1) come from W1 into Y1 (stride N1), rows [N1, N) from W2 into Y2 (stride N - N1): two
// matrices over the same input in one launch. silu1 > 0: Y1's outputs become v sigm(v), v = the sum * silu1 (the GR read's
// SiLU, as op_silu_scale)
template <int G, int RN, int MT>
__global__ void __launch_bounds__(256) k_gemvb(const uint16_t* W1, const uint16_t* W2, int N1, int N, const float* X, float* Y1,
                                               float* Y2, int M, int K, float silu1) {
    constexpr int U = 4, NW = 256 / 32;
    const int grp = threadIdx.x / G, t = threadIdx.x % G, K8 = K / 8;
    const int n0 = (blockIdx.x * (256 / G) + grp) * RN;
    const uint4* wr[RN];
#pragma unroll
    for (int r = 0; r < RN; r++) {
        const int n = n0 + r;
        wr[r] = n >= N ? nullptr : (const uint4*)(n < N1 ? W1 + (size_t)n * K : W2 + (size_t)(n - N1) * K);
    }

    float acc[RN][MT] = {};
    for (int k0 = t; k0 < K8; k0 += G * U) {
        uint4 w[U][RN];
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int r = 0; r < RN; r++)
                w[u][r] = wr[r] && k0 + u * G < K8 ? __ldg(wr[r] + k0 + u * G) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int k = k0 + u * G;
            if (k >= K8)
                break;
#pragma unroll
            for (int m = 0; m < MT; m++) {
                if (m >= M)
                    break;
                const float4 a = *(const float4*)(X + (size_t)m * K + k * 8), b = *(const float4*)(X + (size_t)m * K + k * 8 + 4);
#pragma unroll
                for (int r = 0; r < RN; r++) {
                    const uint4 v = w[u][r];
                    acc[r][m] += __uint_as_float(v.x << 16) * a.x + __uint_as_float(v.x & 0xffff0000u) * a.y +
                                 __uint_as_float(v.y << 16) * a.z + __uint_as_float(v.y & 0xffff0000u) * a.w +
                                 __uint_as_float(v.z << 16) * b.x + __uint_as_float(v.z & 0xffff0000u) * b.y +
                                 __uint_as_float(v.w << 16) * b.z + __uint_as_float(v.w & 0xffff0000u) * b.w;
                }
            }
        }
    }

    __shared__ float red[NW][RN * MT];
#pragma unroll
    for (int r = 0; r < RN; r++)
#pragma unroll
        for (int m = 0; m < MT; m++) {
            float v = acc[r][m];
#pragma unroll
            for (int o = (G < 32 ? G : 32) / 2; o; o /= 2)
                v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][m] = v;
            if (G > 32 && !(threadIdx.x & 31))
                red[threadIdx.x >> 5][r * MT + m] = v;
        }

    if (G > 32) {
        __syncthreads();
        if (t < RN * MT) {
            float s = 0;
            for (int w = 0; w < G / 32; w++)
                s += red[grp * (G / 32) + w][t];
            const int r = t / MT, m = t % MT, n = n0 + r;
            if (n < N && m < M) {
                if (n < N1 && silu1 > 0) {
                    s *= silu1;
                    s *= sigm(s);
                }
                (n < N1 ? Y1 + (size_t)m * N1 + n : Y2 + (size_t)m * (N - N1) + n - N1)[0] = s;
            }
        }
    } else if (!t) {
#pragma unroll
        for (int r = 0; r < RN; r++)
#pragma unroll
            for (int m = 0; m < MT; m++) {
                const int n = n0 + r;
                if (n < N && m < M) {
                    float v = acc[r][m];
                    if (n < N1 && silu1 > 0) {
                        v *= silu1;
                        v *= sigm(v);
                    }
                    (n < N1 ? Y1 + (size_t)m * N1 + n : Y2 + (size_t)m * (N - N1) + n - N1)[0] = v;
                }
            }
    }
}

template <int G, int RN>
static void gemvb(const void* W1, const void* W2, int N1, int N, const float* X, float* Y1, float* Y2, int M, int K, cudaStream_t st,
                  float silu1) {
    const unsigned nb = blocks(N, 256 / G * RN);
    auto* a = (const uint16_t*)W1;
    auto* b = (const uint16_t*)W2;
    if (M == 1)
        cu_launch(k_gemvb<G, RN, 1>, nb, 256, 0, st, a, b, N1, N, X, Y1, Y2, M, K, silu1);
    else if (M == 2)
        cu_launch(k_gemvb<G, RN, 2>, nb, 256, 0, st, a, b, N1, N, X, Y1, Y2, M, K, silu1);
    else if (M <= 4)
        cu_launch(k_gemvb<G, RN, 4>, nb, 256, 0, st, a, b, N1, N, X, Y1, Y2, M, K, silu1);
    else
        cu_launch(k_gemvb<G, RN, 8>, nb, 256, 0, st, a, b, N1, N, X, Y1, Y2, M, K, silu1);
}

template <int G>
static void gemvb_g(const void* W1, const void* W2, int N1, int N, const float* X, float* Y1, float* Y2, int M, int K, cudaStream_t st,
                    float silu1) {
    if (blocks(N, 256 / G * 2) >= 160)   // two rows a group while that still leaves blocks for every SM
        gemvb<G, 2>(W1, W2, N1, N, X, Y1, Y2, M, K, st, silu1);
    else
        gemvb<G, 1>(W1, W2, N1, N, X, Y1, Y2, M, K, st, silu1);
}

bool op_gemvb(const void* W1, int N1, float* Y1, const void* W2, int N2, float* Y2, const float* X, int M, int K, cudaStream_t st,
              float silu1) {
    if (M < 1 || M > 8 || K % 8 || (((uintptr_t)W1 | (uintptr_t)W2 | (uintptr_t)X) & 15))
        return false;
    const int N = N1 + N2, q = std::max(8, K / 8 / 4);   // about 4 loads a thread per row
    if (q >= 256)
        gemvb_g<256>(W1, W2, N1, N, X, Y1, Y2, M, K, st, silu1);
    else if (q >= 64)
        gemvb_g<64>(W1, W2, N1, N, X, Y1, Y2, M, K, st, silu1);
    else if (q >= 32)
        gemvb_g<32>(W1, W2, N1, N, X, Y1, Y2, M, K, st, silu1);
    else
        gemvb_g<8>(W1, W2, N1, N, X, Y1, Y2, M, K, st, silu1);
    return true;
}

// ---- the abliteration's edits

constexpr int EDIT_K = 4, EDIT_D = 8192;   // directions and their width at most
constexpr int EDIT_BLOCK = 1024;             // threads a row

// one row y of D floats less sum_j b_j (b_j . y), by a block of EDIT_BLOCK threads: in(i) an element of y, out(i, v) the
// edited one
template <int DMAX, class In, class Out>
__device__ __forceinline__ void edit_row(const float* b, int k, int D, In in, Out out) {
    constexpr int N = (DMAX + EDIT_BLOCK - 1) / EDIT_BLOCK;
    __shared__ float part[EDIT_K][32];
    const int i0 = threadIdx.x, lane = i0 & 31, warp = i0 >> 5;
    const auto sum = [](float x) {
        for (int o = 16; o; o >>= 1)
            x += __shfl_xor_sync(~0u, x, o);
        return x;
    };

    float v[N], d[EDIT_K] = {};
    for (int n = 0; n < N; n++)
        v[n] = i0 + n * EDIT_BLOCK < D ? in(i0 + n * EDIT_BLOCK) : 0.f;
    for (int n = 0; n < N; n++)
        for (int j = 0; j < EDIT_K; j++)
            if (const int i = i0 + n * EDIT_BLOCK; i < D && j < k)
                d[j] += b[j * D + i] * v[n];

    for (int j = 0; j < k; j++) {
        d[j] = sum(d[j]);
        if (!lane)
            part[j][warp] = d[j];
    }
    __syncthreads();

    if (!warp)
        for (int j = 0; j < k; j++) {
            d[j] = sum(part[j][lane]);
            if (!lane)
                part[j][0] = d[j];
        }
    __syncthreads();

    for (int n = 0; n < N; n++)
        if (const int i = i0 + n * EDIT_BLOCK; i < D) {
            for (int j = 0; j < k; j++)
                v[n] -= part[j][0] * b[j * D + i];
            out(i, v[n]);
        }
}

// ---- GR (hyper-connection) read / write

__global__ void k_silu_scale(float* x, size_t n, float s) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] * s;
        x[i] = v * sigm(v);
    }
}

void op_silu_scale(float* x, size_t n, float scale, cudaStream_t st) {
    cu_launch(k_silu_scale, blocks(n, 256), 256, 0, st, x, n, scale);
}

template <class S> __global__ void k_gr_mix(const float* G, const float* Rh, float* x, int T, float* s) {
    constexpr int D = S::D, NB = S::NB, DR = S::DR;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (s && i < T * NB)
        s[i] = 2.f * sigm(s[i] / NB);
    if (i >= (size_t)T * D)
        return;

    const size_t t = i / D, d = i % D;
    float acc = 0;
#pragma unroll
    for (int c = 0; c < NB; c++)
        acc += sigm(G[t * DR + c * D + d]) * Rh[t * DR + c * D + d];
    x[i] = acc / NB;
}

template <class S> void op_gr_mix(const float* G, const float* Rh, float* x, int T, cudaStream_t st, float* s) {
    cu_launch(k_gr_mix<S>, blocks((size_t)T * S::D, 256), 256, 0, st, G, Rh, x, T, s);
}

// The GR read of decode-sized steps over q8_0 weights in three launches instead of eight, with the same sums in the same order
// (bit for bit op_rms, cu_quant, cu_gemm's GEMVs, op_silu_scale and op_gr_mix): k_gr_norm, k_gr_down, k_gr_up.

// int8 dot of a q8_0 block (34 bytes, 2-byte aligned: the f16 scale, 32 values) with 32 activations
__device__ __forceinline__ void q8_load(const uint8_t* b, uint32_t* q, float& s) {
    s = __half2float(*(const __half*)b);
    const uint32_t* p = (const uint32_t*)((uintptr_t)(b + 2) & ~(uintptr_t)3);
    const int sh = (int)((uintptr_t)(b + 2) & 2) * 8;
    uint32_t w = p[0];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t v = p[i + 1];
        q[i] = __funnelshift_r(w, v, sh);
        w = v;
    }
}
__device__ __forceinline__ int q8_dot(const uint32_t* q, const int8_t* a) {
    const int4 x = ((const int4*)a)[0], y = ((const int4*)a)[1];
    int d = __dp4a((int)q[0], x.x, 0);
    d = __dp4a((int)q[1], x.y, d);
    d = __dp4a((int)q[2], x.z, d);
    d = __dp4a((int)q[3], x.w, d);
    d = __dp4a((int)q[4], y.x, d);
    d = __dp4a((int)q[5], y.y, d);
    d = __dp4a((int)q[6], y.z, d);
    return __dp4a((int)q[7], y.w, d);
}

// a branch of a token a block: Rh = R w / rms(R), and its int8 activations with a scale per 32
__global__ void k_gr_norm(const float* R, const float* w, float* Rh, int8_t* aq, float* as, int nb, int D, float eps) {
    const size_t r0 = (size_t)blockIdx.x * D;
    const float* x = R + r0;
    float ss = 0;
    for (int i = 4 * threadIdx.x; i < D; i += 4 * blockDim.x) {
        const float4 v = *(const float4*)(x + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    const float r = rsqrtf(block_sum(ss) / D + eps);
    const float* g0 = w + (size_t)(blockIdx.x % nb) * D;
    for (int i = 4 * threadIdx.x; i < D; i += 4 * blockDim.x) {
        const float4 v = *(const float4*)(x + i), g = *(const float4*)(g0 + i);
        const float4 y = make_float4(v.x * r * g.x, v.y * r * g.y, v.z * r * g.z, v.w * r * g.w);
        *(float4*)(Rh + r0 + i) = y;
        float m = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
        for (int o = 4; o; o >>= 1)   // 8 lanes: 32 values
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float s = m / 127.0f;
        auto q = [&](float f) { return (uint32_t)(uint8_t)(int8_t)(s > 0 ? __float2int_rn(f / s) : 0); };
        *(uint32_t*)(aq + r0 + i) = q(y.x) | q(y.y) << 8 | q(y.z) << 16 | q(y.w) << 24;
        if (!(i & 31))
            as[(r0 + i) / 32] = s;
    }
}

// a block per output row (HR down rows of W, then NB inject rows of Wi): its 1024-weight segments over 4 warps, then the
// lanes' products summed over the segments in order
template <class S, int MT> __global__ void __launch_bounds__(128)
    k_gr_down(const uint8_t* W, const uint8_t* Wi, size_t ld, const int8_t* aq, const float* as, float* a, float* s, int T) {
    constexpr int NB = S::NB, DR = S::DR, HR = S::HR, NS = DR / 1024, NV = 1088 / 16;
    __shared__ uint4 sb[4][NV + 1];
    __shared__ float part[NS][MT][32];
    const int n = blockIdx.x, wid = threadIdx.x >> 5, l = threadIdx.x & 31;
    const uint4* src = (const uint4*)(n < HR ? W + n * ld : Wi + (n - HR) * ld);
    for (int g = wid; g < NS; g += 4) {
        for (int i = l; i < NV; i += 32)
            sb[wid][i] = __ldg(src + g * NV + i);
        __syncwarp();
        uint32_t q[8];
        float sc;
        q8_load((const uint8_t*)sb[wid] + l * 34, q, sc);
#pragma unroll
        for (int t = 0; t < MT; t++)
            if (t < T)
                part[g][t][l] = sc * (float)q8_dot(q, aq + (size_t)t * DR + g * 1024 + l * 32);
        __syncwarp();
    }
    __syncthreads();

    for (int t = wid; t < T; t += 4) {
        float v = 0;
#pragma unroll
        for (int g = 0; g < NS; g++)
            v = fmaf(part[g][t][l], as[t * (DR / 32) + g * 32 + l], v);
        v = warp_sum(v);
        if (l)
            continue;
        if (n < HR) {
            v *= 1.0f / NB;
            a[t * HR + n] = v * sigm(v);
        } else {
            s[t * NB + n - HR] = 2.f * sigm(v / NB);
        }
    }
}

// a warp per output d: its NB rows of W (d of every branch), a q8_0 block a lane; a's int8 activations made in each block
template <class S, int MT> __global__ void __launch_bounds__(256)
    k_gr_up(const uint8_t* W, size_t ld, const float* a, const float* Rh, float* x, int T) {
    constexpr int D = S::D, NB = S::NB, DR = S::DR, HR = S::HR, Q = HR / 32, NV = Q * 34 / 16;
    __shared__ uint4 sb[8][NB][NV + 1];
    __shared__ int4 qb[MT][HR / 16];
    __shared__ float qs[MT][Q];
    const int wid = threadIdx.x >> 5, l = threadIdx.x & 31, d = blockIdx.x * 8 + wid, c = l / Q, b = l % Q;
    for (int i = l; i < NB * NV; i += 32)
        sb[wid][i / NV][i % NV] = __ldg((const uint4*)(W + (size_t)(i / NV * D + d) * ld) + i % NV);

#pragma unroll
    for (int t = 0; t < MT; t++) {
        if (t >= T)
            break;
        const float v = a[t * HR + threadIdx.x], s = warp_max(fabsf(v)) / 127.0f;
        ((int8_t*)qb[t])[threadIdx.x] = (int8_t)(s > 0 ? __float2int_rn(v / s) : 0);
        if (!l)
            qs[t][wid] = s;
    }
    __syncthreads();

    uint32_t q[8];
    float sc;
    q8_load((const uint8_t*)sb[wid][c] + b * 34, q, sc);
#pragma unroll
    for (int t = 0; t < MT; t++) {
        if (t >= T)
            break;
        float v = sc * (float)q8_dot(q, (const int8_t*)qb[t] + b * 32) * qs[t][b];
#pragma unroll
        for (int o = Q / 2; o; o >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, o);
        v = sigm(v);
        const float* rh = Rh + (size_t)t * DR + d;
        float acc = 0;
#pragma unroll
        for (int i = 0; i < NB; i++) {
            const float g = __shfl_sync(0xffffffffu, v, i * Q);
            if (!l)
                acc = fmaf(g, rh[i * D], acc);
        }
        if (!l)
            x[t * D + d] = acc / NB;
    }
}

// f(integral_constant MT, first row, rows) over passes of up to 8 of T rows
template <class F> static void gr_passes(int T, F&& f) {
    for (int t = 0; t < T; t += 8) {
        const int m = std::min(8, T - t);
        if (m == 1)
            f(std::integral_constant<int, 1>{}, t, m);
        else if (m == 2)
            f(std::integral_constant<int, 2>{}, t, m);
        else if (m <= 4)
            f(std::integral_constant<int, 4>{}, t, m);
        else
            f(std::integral_constant<int, 8>{}, t, m);
    }
}

template <class S> void op_gr_down(const float* R, const float* w, const void* W, const void* Wi, float eps, float* Rh, int8_t* aq,
                                   float* as, float* a, float* s, int T, cudaStream_t st) {
    constexpr int DR = S::DR, HR = S::HR, NB = S::NB;
    cu_launch(k_gr_norm, T * NB, S::D / 4, 0, st, R, w, Rh, aq, as, NB, S::D, eps);
    gr_passes(T, [&](auto mt, int t, int m) {
        cu_launch(k_gr_down<S, decltype(mt)::value>, HR + (Wi ? NB : 0), 128, 0, st, (const uint8_t*)W, (const uint8_t*)Wi,
                  (size_t)DR / 32 * 34, aq + (size_t)t * DR, as + t * (DR / 32), a + t * HR, Wi ? s + t * NB : nullptr, m);
    });
}

template <class S> void op_gr_up(const void* W, const float* a, const float* Rh, float* x, int T, cudaStream_t st) {
    constexpr int D = S::D, HR = S::HR;
    gr_passes(T, [&](auto mt, int t, int m) {
        cu_launch(k_gr_up<S, decltype(mt)::value>, D / 8, 256, 0, st, (const uint8_t*)W, (size_t)HR / 32 * 34, a + t * HR,
                  Rh + (size_t)t * S::DR, x + (size_t)t * D, m);
    });
}

template <class S> __global__ void k_gr_inject(float* s, int n) {
    constexpr int NB = S::NB;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        s[i] = 2.f * sigm(s[i] / NB);
}

template <class S> void op_gr_inject(float* s, int T, cudaStream_t st) {
    cu_launch(k_gr_inject<S>, blocks(T * S::NB, 256), 256, 0, st, s, T * S::NB);
}

template <class S> __global__ void k_gr_write(float* R, const float* s, const float* y, int T) {
    constexpr int D = S::D, NB = S::NB, DR = S::DR;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * DR)
        return;

    const size_t t = i / DR, c = i % DR / D, d = i % D;
    R[i] += s[t * NB + c] * y[t * D + d];
}

template <class S> __global__ void k_gr_write_edit(float* R, const float* s, const float* y, const float* b, int k) {
    constexpr int D = S::D, NB = S::NB, DR = S::DR;
    const size_t t = blockIdx.x;
    const auto write = [&](int d, float v) {
        for (int c = 0; c < NB; c++)
            R[t * DR + c * D + d] += s[t * NB + c] * v;
    };
    edit_row<D>(b, k, D, [&](int d) { return y[t * D + d]; }, write);
}

template <class S> void op_gr_write(float* R, const float* s, const float* y, int T, cudaStream_t st, const Edit& e) {
    if (e.on())
        cu_launch(k_gr_write_edit<S>, T, EDIT_BLOCK, 0, st, R, s, y, e.b, e.k);
    else
        cu_launch(k_gr_write<S>, blocks((size_t)T * S::DR, 256), 256, 0, st, R, s, y, T);
}

// ---- per segment: the recurrent state

static unsigned segs(int T) {
    return T < MS ? T : MS;
}   // grid.y over segments (a segment has >= 1 row)

// element offset of segment s's recurrent state in buffer (current + ahead) % (its buffers) of its slot, stride per buffer
__device__ __forceinline__ size_t sbase(const Meta* m, int s, size_t stride, int ahead) {
    const int slot = m->sslot[s];
    return (sbuf_first(slot, m->n2, m->nc, m->nb) + (m->sbuf[s] + ahead) % sbuf_count(slot, m->n2, m->nc, m->nb)) * stride;
}

// the buffer ahead of the current one that takes the state after token t of segment s (0: not a checkpoint)
__device__ __forceinline__ int ckpt_ahead(const Meta* m, int s, int t) {
    const int k = t - m->s0[s] - m->ckpt[s];
    return m->ckpt[s] >= 0 && k >= 0 && t < m->s0[s] + m->sn[s] - 1 ? k + 1 : 0;
}

// row k of segment s's slot in the undo log
__device__ __forceinline__ float* undo_row(const UndoLog& u, const Meta* m, int s, int k) {
    return u.p + (size_t)m->sslot[s] * u.stride + (size_t)k * u.row;
}

template <bool LOG> __global__ void k_conv_silu(float* x, float* tail, size_t tstride, const float* w, int C, UndoLog u, const Meta* m) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
    if (c >= C || s >= m->nseg)
        return;

    float* tl = tail + sbase(m, s, tstride, 0);
    float t0 = tl[c], t1 = tl[C + c], t2 = tl[2 * C + c];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool drafts = LOG && m->ckpt[s] >= 0;
    if (LOG)
        for (int k = 0; k < m->sbuf[s]; k++) {
            t0 = t1;
            t1 = t2;
            t2 = undo_row(u, m, s, k + 1)[c - C];   // (a row ends with the inputs)
        }
    constexpr int U = 8;   // rows loaded ahead
    float nx[U];
    for (int t = m->s0[s], e = t + m->sn[s], k = 0; t < e; t++, k = (k + 1) % U) {
        if (!k)
#pragma unroll
            for (int i = 0; i < U; i++)
                nx[i] = t + i < e ? x[(size_t)(t + i) * C + c] : 0.f;
        const float in = nx[0], o = w0 * t0 + w1 * t1 + w2 * t2 + w3 * in;
        t0 = t1;
        t1 = t2;
        t2 = in;
#pragma unroll
        for (int i = 0; i + 1 < U; i++)
            nx[i] = nx[i + 1];
        x[(size_t)t * C + c] = o * sigm(o);
        if (LOG) {
            if (drafts && t == m->s0[s]) {
                tl[c] = t0;
                tl[C + c] = t1;
                tl[2 * C + c] = t2;
            } else if (drafts) {
                undo_row(u, m, s, t - m->s0[s])[c - C] = in;
            }
        } else if (const int k = ckpt_ahead(m, s, t)) {
            float* ck = tail + sbase(m, s, tstride, k);
            ck[c] = t0;
            ck[C + c] = t1;
            ck[2 * C + c] = t2;
        }
    }

    if (drafts)
        return;

    tl[c] = t0;
    tl[C + c] = t1;
    tl[2 * C + c] = t2;
}

void op_conv_silu(float* x, float* tail, size_t tstride, const float* w, int T, int C, const Meta* m, cudaStream_t st) {
    cu_launch(k_conv_silu<false>, dim3(blocks(C, 256), segs(T)), 256, 0, st, x, tail, tstride, w, C, UndoLog{}, m);
}

void op_conv_silu(float* x, float* tail, size_t tstride, const float* w, int T, int C, const UndoLog& u, const Meta* m, cudaStream_t st) {
    cu_launch(k_conv_silu<true>, dim3(blocks(C, 256), segs(T)), 256, 0, st, x, tail, tstride, w, C, u, m);
}

__global__ void k_l2heads(float* x, int ld, int heads, int hd) {
    float* r = x + (size_t)(blockIdx.x / heads) * ld + (blockIdx.x % heads) * hd;
    float ss = 0;
    for (int i = threadIdx.x; i < hd; i += blockDim.x)
        ss += r[i] * r[i];
    const float s = rsqrtf(block_sum(ss) + 1e-6f);
    for (int i = threadIdx.x; i < hd; i += blockDim.x)
        r[i] *= s;
}

void op_l2heads(float* x, int T, int ld, int heads, int hd, cudaStream_t st) {
    cu_launch(k_l2heads, T * heads, hd, 0, st, x, ld, heads, hd);
}

// gated delta rule: a block per (v head, 32 of its 128 state columns); 8 groups of 32 threads split the 128 k rows
// (16 each) and hold their 16 x 32 part of the state in registers for the whole segment; per token two sums over the
// groups in shared memory
constexpr int GJ = 32, GG = 8, GI = GD / GG;   // state columns per block, thread groups, k rows per group

// state element i in format ST: 0 f32, 1 f16, 2 bf16
template <int ST> __device__ __forceinline__ float sload(const void* S, size_t i) {
    return ST == 0   ? ((const float*)S)[i]
           : ST == 1 ? __half2float(((const __half*)S)[i])
                     : __uint_as_float((uint32_t)((const uint16_t*)S)[i] << 16);
}

template <int ST> __device__ __forceinline__ void sstore(void* S, size_t i, float v) {
    if (ST == 0)
        ((float*)S)[i] = v;
    else if (ST == 1)
        ((__half*)S)[i] = __float2half(v);
    else
        ((__nv_bfloat16*)S)[i] = __float2bfloat16(v);
}

template <int ST, bool LOG>
__global__ void __launch_bounds__(GJ* GG) k_gdn(const float* qkv, const float* b, const float* a, const float* A, const float* dtb, void* S,
                                                size_t sstride, float* y, UndoLog u, const Meta* m) {
    const int h = blockIdx.x / (GD / GJ), sg = blockIdx.y, gv = gridDim.x / (GD / GJ);   // v head, segment, v heads
    if (sg >= m->nseg)
        return;

    const int jj = threadIdx.x % GJ, g = threadIdx.x / GJ, j = blockIdx.x % (GD / GJ) * GJ + jj, i0 = g * GI, kh = h % GK;
    const int QKV = 2 * GK * GD + gv * GD;
    __shared__ float qs[GD], ks[GD], red[GG][GJ];
    const size_t sh = sbase(m, sg, sstride, 0) + (size_t)h * GD * GD;
    float s[GI];
#pragma unroll
    for (int ii = 0; ii < GI; ii++)
        s[ii] = sload<ST>(S, sh + (i0 + ii) * GD + j);
    const float scale = rsqrtf((float)GD);
    const int ts = m->s0[sg], te = ts + m->sn[sg], again = LOG ? m->sbuf[sg] : 0;
    const bool drafts = LOG && m->ckpt[sg] >= 0;
    float nqk, nv, nb, na;   // the next token's: this thread's q or k element, v, beta and alpha
    auto next = [&](int t) {
        const bool old = LOG && t < ts;
        const float* r = old ? undo_row(u, m, sg, t - ts + again) : qkv + (size_t)t * QKV;
        nqk = r[threadIdx.x / GD * GK * GD + kh * GD + threadIdx.x % GD];
        nv = r[2 * GK * GD + h * GD + j];
        nb = old ? r[QKV + h] : b[t * gv + h];
        na = old ? r[QKV + gv + h] : a[t * gv + h];
    };
    next(ts - again);
    for (int t = ts - again; t < te; t++) {
        const bool old = LOG && t < ts;   // a row of the log
        __syncthreads();
        (threadIdx.x < GD ? qs : ks)[threadIdx.x % GD] = nqk;
        const float beta = 1.f / (1.f + __expf(-nb)), xa = na + dtb[h], v = nv;
        const float alpha = __expf(A[h] * (xa > 20.f ? xa : log1pf(__expf(xa))));
        if (t + 1 < te)
            next(t + 1);
        __syncthreads();

        // what the state recalls for k, summed over the groups
        float mem = 0;
#pragma unroll
        for (int ii = 0; ii < GI; ii++)
            mem += s[ii] * ks[i0 + ii];
        red[g][jj] = mem;
        __syncthreads();
        mem = 0;
#pragma unroll
        for (int k = 0; k < GG; k++)
            mem += red[k][jj];

        // the state update, and the output for q, summed over the groups
        const float e = (v - mem * alpha) * beta;
        float o = 0;
#pragma unroll
        for (int ii = 0; ii < GI; ii++) {
            s[ii] = s[ii] * alpha + ks[i0 + ii] * e;
            o += s[ii] * qs[i0 + ii];
        }

        __syncthreads();
        red[g][jj] = o;
        __syncthreads();
        if (!g && !old) {
            float acc = 0;
#pragma unroll
            for (int k = 0; k < GG; k++)
                acc += red[k][jj];
            y[(size_t)t * gv * GD + h * GD + j] = acc * scale;
        }

        if (const int k = LOG ? drafts && t == ts : ckpt_ahead(m, sg, t)) {
            const size_t sk = sbase(m, sg, sstride, LOG ? 0 : k) + (size_t)h * GD * GD;
#pragma unroll
            for (int ii = 0; ii < GI; ii++)
                sstore<ST>(S, sk + (i0 + ii) * GD + j, s[ii]);
        }
    }
    if (drafts)
        return;

#pragma unroll
    for (int ii = 0; ii < GI; ii++)
        sstore<ST>(S, sh + (i0 + ii) * GD + j, s[ii]);
}

void op_gdn(const float* qkv, const float* b, const float* a, const float* A, const float* dtb, void* S, int sfmt, size_t sstride, float* y,
            int gv, int T, const Meta* m, cudaStream_t st) {
    const dim3 g(gv * (GD / GJ), segs(T));
    const UndoLog u;
    if (sfmt == 1)
        cu_launch(k_gdn<1, false>, g, GJ * GG, 0, st, qkv, b, a, A, dtb, S, sstride, y, u, m);
    else if (sfmt == 2)
        cu_launch(k_gdn<2, false>, g, GJ * GG, 0, st, qkv, b, a, A, dtb, S, sstride, y, u, m);
    else
        cu_launch(k_gdn<0, false>, g, GJ * GG, 0, st, qkv, b, a, A, dtb, S, sstride, y, u, m);
}

void op_gdn(const float* qkv, const float* b, const float* a, const float* A, const float* dtb, void* S, int sfmt, size_t sstride, float* y,
            int gv, int T, const UndoLog& u, const Meta* m, cudaStream_t st) {
    const dim3 g(gv * (GD / GJ), segs(T));
    if (sfmt == 1)
        cu_launch(k_gdn<1, true>, g, GJ * GG, 0, st, qkv, b, a, A, dtb, S, sstride, y, u, m);
    else if (sfmt == 2)
        cu_launch(k_gdn<2, true>, g, GJ * GG, 0, st, qkv, b, a, A, dtb, S, sstride, y, u, m);
    else
        cu_launch(k_gdn<0, true>, g, GJ * GG, 0, st, qkv, b, a, A, dtb, S, sstride, y, u, m);
}

__global__ void k_undo_log(const float* qkv, const float* b, const float* a, int gv, UndoLog u, const Meta* m) {
    const int QKV = 2 * GK * GD + gv * GD, c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
    if (c >= QKV + 2 * gv || s >= m->nseg || m->ckpt[s] < 0)
        return;

    for (int k = 1; k < m->sn[s]; k++) {
        const size_t t = m->s0[s] + k;
        undo_row(u, m, s, k - 1)[c] = c < QKV ? qkv[t * QKV + c] : c < QKV + gv ? b[t * gv + c - QKV] : a[t * gv + c - QKV - gv];
    }
}

void op_undo_log(const float* qkv, const float* b, const float* a, int gv, int T, const UndoLog& u, const Meta* m, cudaStream_t st) {
    cu_launch(k_undo_log, dim3(blocks(2 * GK * GD + gv * GD + 2 * gv, 256), segs(T)), 256, 0, st, qkv, b, a, gv, u, m);
}

__global__ void k_sigmul(float* y, const float* z, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        y[i] *= sigm(z[i]);
}

void op_sigmul(float* y, const float* z, size_t n, cudaStream_t st) {
    cu_launch(k_sigmul, blocks(n, 256), 256, 0, st, y, z, n);
}

// ---- attention

__device__ void rope_cs(float pos, int i, int rd, float base, const Meta* m, float& c, float& s) {
    float th = pos * powf(base, -2.f * i / rd), mag = 1.f;
    if (m->rope_factor != 1.f) {
        const float lo = fmaxf(0.f, floorf(rd * logf(m->rope_original / (64.f * 3.14159265358979323846f)) / (2.f * logf(base))));
        const float hi = fminf(rd - 1.f, ceilf(rd * logf(m->rope_original / (2.f * 3.14159265358979323846f)) / (2.f * logf(base))));
        const float ramp = 1.f - fminf(1.f, fmaxf(0.f, (i - lo) / fmaxf(.001f, hi - lo)));
        th = th / m->rope_factor * (1.f - ramp) + th * ramp;
        mag = 1.f + .1f * logf(m->rope_factor);
    }

    c = cosf(th) * mag;
    s = sinf(th) * mag;
}

__global__ void k_rope(float* x, int ld, int heads, int rd, float base, const Meta* m) {
    float* r = x + (size_t)blockIdx.x * ld;
    const int i = threadIdx.x;
    if (i >= rd / 2)
        return;

    const int pos = m->rp[blockIdx.x / heads][i % 3];
    float c, s;
    rope_cs((float)pos, i, rd, base, m, c, s);
    const float x0 = r[i], x1 = r[i + rd / 2];
    r[i] = x0 * c - x1 * s;
    r[i + rd / 2] = x1 * c + x0 * s;
}

void op_rope(float* x, int rows, int ld, int heads, int rd, float base, const Meta* m, cudaStream_t st) {
    cu_launch(k_rope, rows, 32, 0, st, x, ld, heads, rd, base, m);
}

// KV element formats (KV_*): f32, f16, bf16, e4m3 (FP8 without scales: K is RMS-normed, V saturates at +-448)
__device__ __forceinline__ float e4m3_f(uint32_t b) {
    const uint32_t s = (b & 0x80) << 24, e = b >> 3 & 15, m = b & 7;
    return e ? __uint_as_float(s | (e + 120) << 23 | m << 20) : __uint_as_float(__float_as_uint(m * 0.001953125f) | s);
}

__device__ __forceinline__ uint8_t f_e4m3(float f) {
    const uint32_t s = __float_as_uint(f) >> 24 & 0x80;
    const float a = fminf(fabsf(f), 448.f);
    if (a < 0.015625f)
        return (uint8_t)(s | __float2int_rn(a * 512.f));   // subnormal (8 rounds up to the first normal)
    uint32_t u = __float_as_uint(a);
    u += 0x7ffff + (u >> 20 & 1);
    return (uint8_t)(s | ((u >> 23) - 120) << 3 | (u >> 20 & 7));
}

template <int KT> __device__ __forceinline__ void kv_put(void* c, size_t i, float v) {
    if (KT == 0)
        ((float*)c)[i] = v;
    else if (KT == 1)
        ((__half*)c)[i] = __float2half(v);
    else if (KT == 2)
        ((__nv_bfloat16*)c)[i] = __float2bfloat16(v);
    else
        ((uint8_t*)c)[i] = f_e4m3(v);
}

// element offset of position p's row in a sequence's pages (kvstride: elements a page)
__device__ __forceinline__ size_t kv_row(const int* pages, int p, size_t kvstride, int w) {
    return pages[p / KP] * kvstride + (size_t)(p % KP) * w;
}

template <int KT> __global__ void k_kv_append(const float* k, const float* v, void* Kc, void* Vc, size_t kvstride, int nkv, const Meta* m) {
    const int t = blockIdx.x, w = nkv * AD;
    const size_t o = kv_row((m->page + m->poff[m->tseg[t]]), m->pos[t], kvstride, w);
    for (int i = threadIdx.x; i < w; i += blockDim.x) {
        kv_put<KT>(Kc, o + i, k[(size_t)t * w + i]);
        kv_put<KT>(Vc, o + i, v[(size_t)t * w + i]);
    }
}

void op_kv_append(const float* k, const float* v, void* Kc, void* Vc, size_t kvstride, int kvt, int nkv, int T, const Meta* m,
                  cudaStream_t st) {
    if (kvt == 0)
        cu_launch(k_kv_append<0>, T, 256, 0, st, k, v, Kc, Vc, kvstride, nkv, m);
    else if (kvt == 2)
        cu_launch(k_kv_append<2>, T, 256, 0, st, k, v, Kc, Vc, kvstride, nkv, m);
    else if (kvt == 3)
        cu_launch(k_kv_append<3>, T, 256, 0, st, k, v, Kc, Vc, kvstride, nkv, m);
    else
        cu_launch(k_kv_append<1>, T, 256, 0, st, k, v, Kc, Vc, kvstride, nkv, m);
}

__device__ __forceinline__ void cp16(void* s, const void* g);
__device__ __forceinline__ void cp_commit();
template <int N> __device__ __forceinline__ void cp_wait();
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p);
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p);
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b);
__device__ __forceinline__ uint32_t h2u(float a, float b);

// A tile is up to 128 / (nh / nkv) queries of a segment (32 at most); with the q heads of a KV head they make 128 rows that
// share each key they read.
constexpr int AROWS = 128, AKEYS = 32, AKL = 264;   // rows, keys a pass, halves a shared row

__host__ __device__ inline int attn_tile_queries(int heads) {
    return min(32, AROWS / heads);
}

// at most this many tiles of qt rows hold T rows in nseg segments
static int attn_tiles(int T, int nseg, int qt) {
    return max(T - nseg, 0) / qt + min(T, nseg);
}

static int sm_count() {
    static int sms[16] = {};   // per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (!sms[dev])
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    return sms[dev];
}

// tile b's segment, first row and rows (false past the last tile)
__device__ bool attn_tile(const Meta* m, int b, int qt, int& seg, int& q0, int& nq) {
    for (seg = 0; seg < m->nseg; seg++) {
        const int n = (m->sn[seg] + qt - 1) / qt;
        if (b < n) {
            q0 = m->s0[seg] + b * qt;
            nq = min(qt, m->sn[seg] - b * qt);
            return true;
        }
        b -= n;
    }
    return false;
}

// a block per tile: which of its queries attend to each block of IBLK keys (a bit each), then the blocks with any, in order,
// and their count; ns ints each, 3 ns a tile
__global__ void k_attn_sets(const int* sel, uint32_t* sets, int ns, int qt, const Meta* m) {
    __shared__ int cnt[32];
    const int tid = threadIdx.x, lane = tid & 31, warps = blockDim.x / 32;
    int seg, q0, nq;
    if (!attn_tile(m, blockIdx.x, qt, seg, q0, nq))
        return;

    uint32_t* map = sets + (size_t)blockIdx.x * 3 * ns;
    uint32_t* list = map + ns;
    const int p0 = m->pos[q0], n = (p0 + nq - 1) / IBLK + 1;
    for (int i = tid; i < n; i += blockDim.x)
        map[i] = 0;
    __syncthreads();
    for (int i = tid; i < nq * (ITOP + 1); i += blockDim.x) {
        const int r = i / (ITOP + 1), j = i % (ITOP + 1), p = p0 + r;
        const int* s = sel + (size_t)(q0 + r) * ITOP;
        int b = j;   // before ITOP complete blocks: all of them and the tail
        if (s[0] >= 0)
            b = j < ITOP ? s[j] : (p + 1) % IBLK ? p / IBLK : n;
        if (b <= p / IBLK)
            atomicOr(map + b, 1u << r);
    }

    __syncthreads();
    int c = 0;
    for (int b = tid; b - tid < n; b += blockDim.x) {
        const bool any = b < n && map[b];
        const uint32_t w = __ballot_sync(~0u, any);
        if (!lane)
            cnt[tid >> 5] = __popc(w);
        __syncthreads();
        int o = c + __popc(w & ((1u << lane) - 1));
        for (int i = 0; i < warps; i++) {
            o += i < tid >> 5 ? cnt[i] : 0;
            c += cnt[i];
        }

        if (any)
            list[o] = b;
        __syncthreads();
    }

    if (!tid)
        list[ns] = c;
}

template <int KT> struct AttnMem {
    static constexpr int EB = KT == 0 ? 4 : KT == 3 ? 1 : 2, NR = KT ? 256 : 64;   // bytes an element, blocks in the ring
    __half kv[2 * AKEYS][AKL];                                                     // a pass's keys, then their values
    uint8_t raw[2 * AKEYS * AD * EB];                                              // the next pass's, as stored
    int b[NR], page[NR];   // blocks of IBLK keys and their pages, looked up half a ring ahead
    uint32_t mask[NR];     // the queries that attend to each
};

// The keys in parts, every gridDim.z-th in a block per tile and KV head, a warp per 16 rows; q.K, the softmax and P V as flash
// attention, with the next pass's keys and values loading meanwhile. sets (may be null: every block): k_attn_sets'. k_attn_merge
// joins the parts.
template <int KT> __global__ void __launch_bounds__(256)
    k_attn(const float* q, const void* Kc, const void* Vc, size_t stride, int nh, int nkv, float* tmp, int parts, const uint32_t* sets,
           int ns, const Meta* m) {
    extern __shared__ __align__(16) uint8_t smem[];
    AttnMem<KT>& s = *(AttnMem<KT>*)smem;
    constexpr int EB = AttnMem<KT>::EB, RC = AD * EB / 16, PE = AKEYS / IBLK, HALF = AttnMem<KT>::NR / 2 / PE;
    constexpr float KS = KT == 3 ? 256.f : 1.f;   // s.kv's scale
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, kh = blockIdx.y, G = nh / nkv;
    int seg, q0, nq, part = blockIdx.z;
    if (!attn_tile(m, blockIdx.x, attn_tile_queries(G), seg, q0, nq))
        return;

    const int p0 = m->pos[q0], end = p0 + nq;
    const int* pages = m->page + m->poff[seg];
    const uint32_t *map = sets ? sets + (size_t)blockIdx.x * 3 * ns : nullptr, *list = map + ns;
    const int n = sets ? (int)list[ns] : (end + IBLK - 1) / IBLK, passes = (n + PE - 1) / PE;   // blocks of keys

    // the warp's rows g and g + 8: the query in the tile, the head; their q as the A operand
    int qi[2], hd[2];
    uint32_t qf[16][4];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int row = (tid >> 5) * 16 + g + 8 * r;
        qi[r] = row / G;
        hd[r] = row % G;
        const float* x = q + ((size_t)(q0 + min(qi[r], nq - 1)) * nh + kh * G + hd[r]) * AD + 2 * t;
#pragma unroll
        for (int k = 0; k < 16; k++)
#pragma unroll
            for (int i = 0; i < 2; i++)
                qf[k][2 * i + r] = h2u(x[k * 16 + i * 8], x[k * 16 + i * 8 + 1]);
    }

    auto look = [&](int k) {   // the blocks of passes k .. k + HALF - 1
        for (int i = tid; i < HALF * PE; i += 256) {
            const int e = (part + (k + i / PE) * parts) * PE + i % PE, b = sets ? (int)list[min(e, n - 1)] : min(e, n - 1);
            const int at = k % (2 * HALF) * PE + i;
            s.b[at] = b;
            s.page[at] = pages[b / (KP / IBLK)];
            s.mask[at] = e >= n ? 0 : sets ? map[b] : ~0u;
        }
    };
    auto fetch = [&](int k) {
#pragma unroll
        for (int i = tid; i < 2 * AKEYS * RC; i += 256) {
            const int r = i / RC, at = k % (2 * HALF) * PE + r % AKEYS / IBLK, j = min(s.b[at] * IBLK + r % IBLK, end - 1);
            const size_t a = s.page[at] * stride + (size_t)(j % KP) * nkv * AD + kh * AD;
            cp16(s.raw + i * 16, (const uint8_t*)(r < AKEYS ? Kc : Vc) + a * EB + i % RC * 16);
        }
        cp_commit();
    };

    const __half* kp = s.kv[(lane >> 4) * 8 + (lane & 7)] + ((lane >> 3) & 1) * 8;
    const __half* vp = s.kv[AKEYS + (lane & 7) + ((lane >> 3) & 1) * 8] + (lane >> 4) * 8;
    for (; part < parts; part += gridDim.z) {
        const int np = (passes - part + parts - 1) / parts;
        float o[32][4] = {}, mx[2] = { -1e30f, -1e30f }, den[2] = {};
        if (np > 0) {
            __syncthreads();
            look(0);
            __syncthreads();
            fetch(0);
        }

        for (int k = 0; k < np; k++) {
            cp_wait<0>();
            __syncthreads();
#pragma unroll
            for (int i = tid; i < 2 * AKEYS * AD / 8; i += 256) {   // 8 elements; e4m3's bits moved into a half's are the value / 256
                uint32_t h[4];
                if constexpr (KT == 3) {
                    const uint2 w = ((const uint2*)s.raw)[i];
                    h[0] = __byte_perm(w.x, 0, 0x4140);
                    h[1] = __byte_perm(w.x, 0, 0x4342);
                    h[2] = __byte_perm(w.y, 0, 0x4140);
                    h[3] = __byte_perm(w.y, 0, 0x4342);
                    for (int c = 0; c < 4; c++)
                        h[c] = (h[c] + (h[c] & 0x00800080u)) << 7;
                } else if constexpr (KT == 0) {
                    const float* w = (const float*)s.raw + i * 8;
                    for (int c = 0; c < 4; c++)
                        h[c] = h2u(w[2 * c], w[2 * c + 1]);
                } else {
                    const uint4 w = ((const uint4*)s.raw)[i];
                    const uint32_t v[4] = { w.x, w.y, w.z, w.w };
                    for (int c = 0; c < 4; c++)
                        h[c] = KT == 1 ? v[c] : h2u(__uint_as_float(v[c] << 16), __uint_as_float(v[c] & 0xffff0000u));
                }
                *(uint4*)(s.kv[i / (AD / 8)] + i % (AD / 8) * 8) = make_uint4(h[0], h[1], h[2], h[3]);
            }

            if ((k + 1) % HALF == 0 && k + 1 < np)
                look(k + 1);
            __syncthreads();
            if (k + 1 < np)
                fetch(k + 1);

            float sc[4][4] = {};
#pragma unroll
            for (int i = 0; i < 16; i++)
#pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    uint32_t v[4];
                    ldsm4(v, kp + j * 8 * AKL + i * 16);
                    mma(sc[j], qf[i], v);
                    mma(sc[j + 1], qf[i], v + 2);
                }

            float next[2] = { mx[0], mx[1] }, old[2];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int at = k % (2 * HALF) * PE + j * 2 + (t >> 1), p = s.b[at] * IBLK + (t & 1) * 2 - p0;
                const uint32_t mask = s.mask[at];
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int r = e >> 1;
                    sc[j][e] = (mask >> qi[r] & 1) && p + (e & 1) <= qi[r] ? sc[j][e] * (KS * 1.44269504f / 16.f) : -1e30f;
                    next[r] = fmaxf(next[r], sc[j][e]);
                }
            }
#pragma unroll
            for (int r = 0; r < 2; r++) {
                next[r] = fmaxf(next[r], __shfl_xor_sync(~0u, next[r], 1));
                next[r] = fmaxf(next[r], __shfl_xor_sync(~0u, next[r], 2));
                old[r] = exp2f(mx[r] - next[r]);
                mx[r] = next[r];
                den[r] *= old[r];
            }

            uint32_t pf[2][4];
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const float a = exp2f(sc[j][2 * r] - mx[r]), b = exp2f(sc[j][2 * r + 1] - mx[r]);
                    den[r] += a + b;
                    pf[j >> 1][(j & 1) * 2 + r] = h2u(a, b);
                }
#pragma unroll
            for (int d = 0; d < 32; d++)
#pragma unroll
                for (int e = 0; e < 4; e++)
                    o[d][e] *= old[e >> 1];
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int d = 0; d < 32; d += 2) {
                    uint32_t v[4];
                    ldsm4t(v, vp + i * 16 * AKL + d * 8);
                    mma(o[d], pf[i], v);
                    mma(o[d + 1], pf[i], v + 2);
                }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            den[r] += __shfl_xor_sync(~0u, den[r], 1);
            den[r] += __shfl_xor_sync(~0u, den[r], 2);
            if (qi[r] >= nq)
                continue;

            float* dst = tmp + (((size_t)(q0 + qi[r]) * nh + kh * G + hd[r]) * parts + part) * (AD + 2);
            if (np > 0)
#pragma unroll
                for (int d = 0; d < 32; d++)
#pragma unroll
                    for (int e = 0; e < 2; e++)
                        dst[d * 8 + 2 * t + e] = o[d][2 * r + e] * KS;
            if (!t) {
                dst[AD] = mx[r] * .69314718056f;
                dst[AD + 1] = den[r];
            }
        }
    }
}

__global__ void k_attn_merge(const float* tmp, const float* gate, float* out, int parts) {
    const int row = blockIdx.x, d = threadIdx.x;
    const float* src = tmp + (size_t)row * parts * (AD + 2);
    float mx = -INFINITY, sum = 0, acc = 0;
    for (int i = 0; i < parts; i++)
        mx = fmaxf(mx, src[i * (AD + 2) + AD]);
    for (int i = 0; i < parts; i++) {
        const float* p = src + i * (AD + 2);
        if (!(p[AD + 1] > 0))   // no keys
            continue;
        const float scale = __expf(p[AD] - mx);
        sum += p[AD + 1] * scale;
        acc += p[d] * scale;
    }

    out[(size_t)row * AD + d] = acc / sum * sigm(gate[(size_t)row * 2 * AD + AD + d]);
}

void op_attn(const float* q, const void* Kc, const void* Vc, size_t kvstride, int kvt, int nh, int nkv, const float* qg, float* out, int T,
             int nseg, int ctx, const Meta* m, const int* sel, cudaStream_t st, float* tmp, float* sets) {
    // the keys in as many parts as fill the GPU's SMs best, a block each. Decode steps: a graph serves any segments, and a fixed
    // split keeps a sequence's sums independent of the others' rows; a block takes several parts where there are many rows (as
    // short a run as possible, a block's start counted as one more part)
    const int qt = attn_tile_queries(nh / nkv), ns = idx_stride(ctx), sms = sm_count(), tiles = T > 16 ? attn_tiles(T, nseg, qt) : T;
    int parts = T > 16 ? 1 : 32, nz = 1;
    auto rounds = [&](int p) { return (tiles * nkv * p + sms - 1) / sms; };
    for (int p = 2; T > 16 && p <= min(32, 8 * MT / T); p++)   // (tmp's size)
        if (rounds(p) * parts < rounds(parts) * p)
            parts = p;
    auto cost = [&](int z) { return rounds(z) * ((parts + z - 1) / z + 1); };
    for (int z = 2; z <= parts; z++)
        if (T > 16 || cost(z) < cost(nz))
            nz = z;

    if (sel)
        cu_launch(k_attn_sets, tiles, 512, 0, st, sel, (uint32_t*)sets, ns, qt, m);
    auto run = [&](auto kt) {
        constexpr int KT = decltype(kt)::value;
        cudaFuncSetAttribute(k_attn<KT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(AttnMem<KT>));
        cu_launch(k_attn<KT>, dim3(tiles, nkv, nz), 256, sizeof(AttnMem<KT>), st, q, Kc, Vc, kvstride, nh, nkv, tmp, parts,
                  sel ? (const uint32_t*)sets : nullptr, ns, m);
    };
    if (kvt == 0)
        run(std::integral_constant<int, 0>{});
    else if (kvt == 1)
        run(std::integral_constant<int, 1>{});
    else if (kvt == 2)
        run(std::integral_constant<int, 2>{});
    else
        run(std::integral_constant<int, 3>{});
    cu_launch(k_attn_merge, T * nh, 256, 0, st, tmp, qg, out, parts);
}

// ---- QSA's indexer

// a block of IDIM threads per token: its raw key and its rotary position into its page
__global__ void k_idx_put(const float* k, float* Ic, const Meta* m) {
    const int t = blockIdx.x, p = m->pos[t];
    float* pg = Ic + (size_t)(m->page + m->poff[m->tseg[t]])[p / KP] * IPAGE;
    pg[(size_t)(p % KP) * IDIM + threadIdx.x] = k[(size_t)t * IDIM + threadIdx.x];
    if (threadIdx.x < 3)
        pg[(KP + KP / IBLK) * IDIM + (p % KP) * 3 + threadIdx.x] = (float)m->rp[t][threadIdx.x];
}

// a block of IDIM threads per token that completes a block: the mean of the block's raw keys, RMS-normed, rotated at
// its first token's rotary position
__global__ void k_idx_block(float* Ic, const float* kn, float eps, float base, const Meta* m) {
    __shared__ float v[IDIM];
    const int t = blockIdx.x, p = m->pos[t], i = threadIdx.x;
    if ((p + 1) % IBLK)
        return;

    const int p0 = p + 1 - IBLK;   // the block's first position
    float* pg = Ic + (size_t)(m->page + m->poff[m->tseg[t]])[p / KP] * IPAGE;
    float x = 0;
    for (int k = 0; k < IBLK; k++)
        x += pg[(size_t)(p0 % KP + k) * IDIM + i];
    x /= IBLK;
    v[i] = x * rsqrtf(block_sum(x * x) / IDIM + eps) * kn[i];
    __syncthreads();
    float y = v[i];
    if (i < 64) {   // rotate-half on the first 64 dims, as op_rope
        const int r = i % 32;
        const float pos = pg[(KP + KP / IBLK) * IDIM + (p0 % KP) * 3 + r % 3];
        float c, s;
        rope_cs(pos, r, 64, base, m, c, s);
        y = i < 32 ? v[r] * c - v[r + 32] * s : v[r + 32] * c + v[r] * s;
    }

    pg[(size_t)KP * IDIM + (size_t)(p0 % KP) / IBLK * IDIM + i] = y;
}

void op_idx_append(const float* k, float* Ic, const float* kn, float eps, float base, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_idx_put, T, IDIM, 0, st, k, Ic, m);
    cu_launch(k_idx_block, T, IDIM, 0, st, Ic, kn, eps, base, m);
}

__global__ void k_idx_scores(const float* q, const float* Ic, float* scores, int stride, const Meta* m) {
    __shared__ float qs[IHEADS * IDIM];
    const int t = blockIdx.y, nb = (m->pos[t] + 1) / IBLK, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (nb <= ITOP)
        return;

    const int* pages = m->page + m->poff[m->tseg[t]];
    for (int i = threadIdx.x; i < IHEADS * IDIM; i += blockDim.x)
        qs[i] = q[(size_t)t * IHEADS * IDIM + i];
    __syncthreads();
    for (int b = blockIdx.x * 8 + warp; b < nb; b += gridDim.x * 8) {
        const float* key = Ic + (size_t)pages[b * IBLK / KP] * IPAGE + (size_t)KP * IDIM + (b % (KP / IBLK)) * IDIM;
        float v[4], s = 0;
        for (int i = 0; i < 4; i++)
            v[i] = key[lane + 32 * i];
        for (int h = 0; h < IHEADS; h++) {
            float d = 0;
            for (int i = 0; i < 4; i++)
                d += qs[h * IDIM + lane + 32 * i] * v[i];
            s += fmaxf(warp_sum(d), 0.f);
        }

        if (!lane)
            scores[(size_t)t * stride + b] = s;
    }
}

// the same sums for prompt-sized steps: a block takes up to 32 queries of a segment, a warp 4 keys at a time. Each lane has its 4
// elements' part of the 32 queries' products with it; halving over the lanes leaves it one query's sum.
constexpr int IQT = 32;
struct IdxMem {
    float4 q[IHEADS][IQT][32];   // each query's elements lane, lane + 32, + 64, + 96
};

__global__ void __launch_bounds__(256) k_idx_scores_tile(const float* q, const float* Ic, float* scores, int stride, const Meta* m) {
    extern __shared__ __align__(16) uint8_t smem[];
    IdxMem& s = *(IdxMem*)smem;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x / 32;
    int seg, q0, nq;
    if (!attn_tile(m, blockIdx.y, IQT, seg, q0, nq))
        return;

    const int p0 = m->pos[q0], nb = (p0 + nq) / IBLK;   // the last query's blocks
    if (nb <= ITOP)
        return;

    const int* pages = m->page + m->poff[seg];
    for (int i = threadIdx.x; i < IHEADS * IQT * 32; i += blockDim.x) {
        const int h = i / (IQT * 32), r = i / 32 % IQT;
        const float* x = q + ((size_t)(q0 + min(r, nq - 1)) * IHEADS + h) * IDIM + lane;
        s.q[h][r][lane] = make_float4(x[0], x[32], x[64], x[96]);
    }

    __syncthreads();
    constexpr int NK = 4;   // keys at a time (a page holds a multiple)
    for (int b = (blockIdx.x * warps + warp) * NK; b < nb; b += gridDim.x * warps * NK) {
        const float* key = Ic + (size_t)pages[b * IBLK / KP] * IPAGE + (size_t)KP * IDIM + (b % (KP / IBLK)) * IDIM + lane;
        float k[NK][4], sum[NK] = {};
#pragma unroll
        for (int i = 0; i < NK * 4; i++)
            k[i / 4][i % 4] = key[i * 32];
#pragma unroll
        for (int h = 0; h < IHEADS; h++) {
            float d[NK][IQT];
#pragma unroll
            for (int r = 0; r < IQT; r++) {
                const float4 x = s.q[h][r][lane];
#pragma unroll
                for (int i = 0; i < NK; i++)
                    d[i][r] = x.w * k[i][3] + (x.z * k[i][2] + (x.y * k[i][1] + x.x * k[i][0]));
            }
#pragma unroll
            for (int i = 0; i < NK; i++) {
#pragma unroll
                for (int o = 16; o; o >>= 1)   // (warp_sum's order)
#pragma unroll
                    for (int r = 0; r < o; r++) {
                        const bool hi = lane & o;
                        d[i][r] = (hi ? d[i][r + o] : d[i][r]) + __shfl_xor_sync(~0u, hi ? d[i][r] : d[i][r + o], o);
                    }
                sum[i] += fmaxf(d[i][0], 0.f);
            }
        }
#pragma unroll
        for (int i = 0; i < NK; i++)
            if (lane < nq && b + i < (p0 + lane + 1) / IBLK)
                scores[(size_t)(q0 + lane) * stride + b + i] = sum[i];
    }
}

// A block per query: the ITOP best scores, ties to the earlier block, in order. Radix selection of the last kept key (score, then
// position) over 8 bits a scan; once few keys share its prefix they are ranked against each other.
constexpr int ICAND = 512;

__global__ void __launch_bounds__(1024) k_idx_top(const float* scores, int stride, int* sel, const Meta* m) {
    using Key = unsigned long long;
    __shared__ unsigned hist[8][256], warp[8];   // (8 copies: most scores share their first bits)
    __shared__ Key cand[ICAND], prefix;
    __shared__ int rank, count, same, ix[ITOP];
    const int t = blockIdx.x, nb = (m->pos[t] + 1) / IBLK, tid = threadIdx.x;
    int* out = sel + (size_t)t * ITOP;
    if (nb <= ITOP) {
        if (!tid)
            out[0] = -1;
        return;
    }

    const float* sc = scores + (size_t)t * stride;
    auto each = [&](auto f) {   // every block's key
        for (int b = 4 * tid; b < nb; b += 4 * 1024) {
            const float4 v = *(const float4*)(sc + b);
            const float s[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int i = 0; i < 4; i++)
                if (b + i < nb)
                    f((Key)__float_as_uint(s[i]) << 32 | (0xffffffffu - (unsigned)(b + i)), b + i);
        }
        __syncthreads();
    };
    if (!tid) {
        prefix = 0;
        rank = ITOP;
        count = 0;
    }

    Key mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        for (int i = tid; i < 8 * 256; i += 1024)
            hist[i / 256][i % 256] = 0;
        __syncthreads();
        const Key p = prefix;
        each([&](Key k, int) {
            if ((k & mask) == p)
                atomicAdd(&hist[tid & 7][(k >> shift) & 255], 1u);
        });
        if (tid < 256) {
            unsigned h = 0;
            for (int i = 0; i < 8; i++)
                h += hist[i][tid];
            hist[0][tid] = h;
            for (int o = 16; o; o >>= 1)
                h += __shfl_xor_sync(~0u, h, o);
            if (!(tid & 31))
                warp[tid >> 5] = h;
        }

        __syncthreads();
        if (!tid) {   // the digit of the key of this rank, from the top
            int j = 7;
            for (; rank > (int)warp[j]; j--)
                rank -= warp[j];
            for (j = j * 32 + 31; rank > (int)hist[0][j]; j--)
                rank -= hist[0][j];
            prefix |= (Key)j << shift;
            same = hist[0][j];
        }

        mask |= 255ull << shift;
        __syncthreads();
        if (same <= ICAND)
            break;
    }

    // the keys that share the prefix: the one of this rank
    const Key p = prefix;
    each([&](Key k, int) {
        if ((k & mask) == p)
            cand[atomicAdd(&count, 1)] = k;
    });
    const int n = count;
    if (tid < n) {
        const Key k = cand[tid];
        int above = 0;
        for (int i = 0; i < n; i++)
            above += cand[i] > k;
        if (above == rank - 1)
            prefix = k;
    }

    __syncthreads();
    if (!tid)
        count = 0;
    __syncthreads();
    const Key last = prefix;
    each([&](Key k, int b) {
        if (k >= last)
            ix[atomicAdd(&count, 1)] = b;
    });
    for (int k = 2; k <= ITOP; k <<= 1) {
        for (int j = k >> 1; j; j >>= 1) {
            if (tid < ITOP) {
                const int other = tid ^ j;
                if (other > tid && (ix[tid] > ix[other]) == ((tid & k) == 0)) {
                    const int v = ix[tid];
                    ix[tid] = ix[other];
                    ix[other] = v;
                }
            }

            __syncthreads();
        }
    }

    if (tid < ITOP)
        out[tid] = ix[tid];
}

void op_idx_select(const float* q, const float* Ic, int* sel, int T, int nseg, int ctx, const Meta* m, cudaStream_t st, float* scores) {
    const int stride = idx_stride(ctx);
    if (T > 16) {
        const int tiles = attn_tiles(T, nseg, IQT);
        cudaFuncSetAttribute(k_idx_scores_tile, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(IdxMem));
        cu_launch(k_idx_scores_tile, dim3(max(1, sm_count() / tiles), tiles), 256, sizeof(IdxMem), st, q, Ic, scores, stride, m);
    } else {
        cu_launch(k_idx_scores, dim3(128, T), 256, 0, st, q, Ic, scores, stride, m);
    }

    cu_launch(k_idx_top, T, 1024, 0, st, scores, stride, sel, m);
}

// ---- elementwise, gathers

__global__ void k_add(float* x, const float* y, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        x[i] += y[i];
}

void op_add(float* x, const float* y, size_t n, cudaStream_t st) {
    cu_launch(k_add, blocks(n, 256), 256, 0, st, x, y, n);
}

template <bool ADD> __global__ void k_edit(float* x, const float* y, int ld, const float* b, int k, int D) {
    x += (size_t)blockIdx.x * ld;
    y += (size_t)blockIdx.x * ld;
    edit_row<EDIT_D>(b, k, D, [&](int i) { return y[i]; }, [&](int i, float v) { x[i] = ADD ? x[i] + v : v; });
}

void op_edit(float* y, int ld, const Edit& e, int T, int D, cudaStream_t st) {
    if (e.on())
        cu_launch(k_edit<false>, T, EDIT_BLOCK, 0, st, y, y, ld, e.b, e.k, D);
}

void op_add_edit(float* x, const float* y, const Edit& e, int T, int D, cudaStream_t st) {
    if (e.on())
        cu_launch(k_edit<true>, T, EDIT_BLOCK, 0, st, x, y, D, e.b, e.k, D);
    else
        op_add(x, y, (size_t)T * D, st);
}

__global__ void k_copy(float* x, const float* y, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = y[i];
}

void op_copy(float* x, const float* y, size_t n, cudaStream_t st) {
    cu_launch(k_copy, blocks(n, 256), 256, 0, st, x, y, n);
}

__global__ void k_copies(Copies c) {
    const int k = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c.n[k])
        ((uint32_t*)c.x[k])[i] = ((const uint32_t*)c.y[k])[i];
}

void op_copies(const Copies& c, cudaStream_t st) {
    const int n = std::max(std::max(c.n[0], c.n[1]), std::max(c.n[2], c.n[3]));
    cu_launch(k_copies, dim3(blocks(n, 256), 4), 256, 0, st, c);
}

__global__ void k_silumul(float* y, const float* z, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        y[i] *= z[i] * sigm(z[i]);
}

void op_silumul(float* y, const float* z, size_t n, cudaStream_t st) {
    cu_launch(k_silumul, blocks(n, 256), 256, 0, st, y, z, n);
}

__global__ void k_gather_rows(const float* R, int ld, float* out, const Meta* m) {
    const float* r = R + (size_t)m->lrow[blockIdx.x] * ld;
    for (int i = threadIdx.x; i < ld; i += blockDim.x)
        out[(size_t)blockIdx.x * ld + i] = r[i];
}

void op_gather_rows(const float* R, int ld, int n, float* out, const Meta* m, cudaStream_t st) {
    cu_launch(k_gather_rows, n, 256, 0, st, R, ld, out, m);
}

__global__ void k_gather_idx(const float* x, int ld, const int* idx, float* out) {
    const float* r = x + (size_t)idx[blockIdx.x] * ld;
    for (int i = threadIdx.x; i < ld; i += blockDim.x)
        out[(size_t)blockIdx.x * ld + i] = r[i];
}

void op_gather_idx(const float* x, int ld, const int* idx, int n, float* out, cudaStream_t st) {
    if (n > 0)
        cu_launch(k_gather_idx, n, 256, 0, st, x, ld, idx, out);
}

template <class S> __global__ void k_add_streams(float* R, const float* y, int T) {
    constexpr int D = S::D, DR = S::DR;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < (size_t)T * DR)
        R[i] += y[i / DR * D + i % D];
}

template <class S> void op_add_streams(float* R, const float* y, int T, cudaStream_t st) {
    cu_launch(k_add_streams<S>, blocks((size_t)T * S::DR, 256), 256, 0, st, R, y, T);
}

// one block per row: each thread's best (first on ties), then a block reduction
__global__ void k_argmax_rows(const float* x, int n, const int* map, int* out, float* prob) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* r = x + (size_t)blockIdx.x * n;
    float v = -INFINITY;
    int ix = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = rankable(r[i]);
        if (x > v) {
            v = x;
            ix = i;
        }
    }

    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
        if (ov > v || (ov == v && oi < ix)) {
            v = ov;
            ix = oi;
        }
    }

    const int l = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (!l) {
        bv[w] = v;
        bi[w] = ix;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < (int)(blockDim.x >> 5); k++) {
            if (bv[k] > v || (bv[k] == v && bi[k] < ix)) {
                v = bv[k];
                ix = bi[k];
            }
        }

        out[blockIdx.x] = map ? map[ix] : ix;
        bv[0] = v;
    }

    if (!prob)
        return;
    __syncthreads();
    const float mx = bv[0];
    float se = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        se += __expf(r[i] - mx);
    se = block_sum(se);
    if (threadIdx.x == 0)
        prob[blockIdx.x] = 1.f / se;
}

// the wide path: AB blocks per row each find their chunk's maximum (the first index of it), and the sum of exp(x - it)
// for the probability; then one block per row merges them. Scratch: AB * 3 floats a row.
constexpr int AB = 64;

__global__ void k_argmax_part(const float* x, int n, float* part, bool prob) {
    __shared__ float bv[8], bs[8];
    __shared__ int bi[8];
    const int row = blockIdx.y, b = blockIdx.x, l = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float* r = x + (size_t)row * n;
    const int lo = (int)((long long)n * b / AB), hi = (int)((long long)n * (b + 1) / AB);
    float v = -INFINITY;
    int ix = 0x7fffffff;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const float x = rankable(r[i]);
        if (x > v) {
            v = x;
            ix = i;
        }
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
        if (ov > v || (ov == v && oi < ix)) {
            v = ov;
            ix = oi;
        }
    }
    if (!l) {
        bv[w] = v;
        bi[w] = ix;
    }
    __syncthreads();
    v = bv[0];
    ix = bi[0];
    for (int k = 1; k < (int)(blockDim.x >> 5); k++)
        if (bv[k] > v || (bv[k] == v && bi[k] < ix)) {
            v = bv[k];
            ix = bi[k];
        }

    float s = 0;
    if (prob) {
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x)
            s += __expf(r[i] - v);
        for (int o = 16; o; o >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, o);
        if (!l)
            bs[w] = s;
        __syncthreads();
        s = 0;
        for (int k = 0; k < (int)(blockDim.x >> 5); k++)
            s += bs[k];
    }

    if (threadIdx.x == 0) {
        float* p = part + ((size_t)row * AB + b) * 3;
        p[0] = v;
        p[1] = __int_as_float(ix);
        p[2] = s;
    }
}

__global__ void k_argmax_fin(const float* part, const int* map, int* out, float* prob) {
    __shared__ float bv[AB / 32];
    __shared__ int bi[AB / 32];
    __shared__ float gm;
    const float* p = part + ((size_t)blockIdx.x * AB + threadIdx.x) * 3;
    float v = p[0], s = p[2];
    int ix = __float_as_int(p[1]);
    const float v0 = v;
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
        if (ov > v || (ov == v && oi < ix)) {
            v = ov;
            ix = oi;
        }
    }
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (!l) {
        bv[w] = v;
        bi[w] = ix;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        v = bv[0];
        ix = bi[0];
        for (int k = 1; k < AB / 32; k++)
            if (bv[k] > v || (bv[k] == v && bi[k] < ix)) {
                v = bv[k];
                ix = bi[k];
            }
        out[blockIdx.x] = map ? map[ix] : ix;
        gm = v;
    }

    if (!prob)
        return;
    __syncthreads();
    float e = v0 > -INFINITY ? s * __expf(v0 - gm) : 0.f;   // this block's sum at the row's maximum
    for (int o = 16; o; o >>= 1)
        e += __shfl_xor_sync(0xffffffffu, e, o);
    __shared__ float bs[AB / 32];
    if (!l)
        bs[w] = e;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0;
        for (int k = 0; k < AB / 32; k++)
            t += bs[k];
        prob[blockIdx.x] = 1.f / t;
    }
}

void op_argmax_rows(const float* x, int rows, int n, const int* map, int* out, cudaStream_t st, float* prob, float* scratch) {
    if (rows <= 0)
        return;
    if (!scratch) {
        cu_launch(k_argmax_rows, rows, 1024, 0, st, x, n, map, out, prob);
        return;
    }

    cu_launch(k_argmax_part, dim3(AB, rows), 256, 0, st, x, n, scratch, prob != nullptr);
    cu_launch(k_argmax_fin, rows, AB, 0, st, (const float*)scratch, map, out, prob);
}

__global__ void k_embed_rows(const uint16_t* table, const int* inv, const int* ids, int n, float* out) {
    const int r = inv[ids[blockIdx.x]];
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        out[(size_t)blockIdx.x * n + i] = r < 0 ? 0.f : __uint_as_float((uint32_t)table[(size_t)r * n + i] << 16);
}

void op_embed_rows(const uint16_t* table, const int* inv, const int* ids, int rows, int n, float* out, cudaStream_t st) {
    if (rows > 0)
        cu_launch(k_embed_rows, rows, 256, 0, st, table, inv, ids, n, out);
}

// ---- sampling candidates: every value of a row at or above a threshold that leaves at least k above it

// a float's order as an unsigned key (larger float, larger key)
__device__ __forceinline__ uint32_t okey(float v) {
    const uint32_t u = __float_as_uint(v);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

constexpr int CB = 64;   // blocks a row

// level 0: a histogram of each key's top CAND_BITS bits; level 1 (sel: each row's level-0 bin): of the next CAND_BITS
// bits of the keys in that bin. A warp takes 32 values at a time and adds each bin's lanes in one atomic (logits crowd
// into few bins)
__global__ void k_cand_hist(const float* x, int n, uint32_t* hist, const uint32_t* sel) {
    __shared__ uint32_t h[CAND_BINS];
    for (int i = threadIdx.x; i < CAND_BINS; i += blockDim.x)
        h[i] = 0;
    __syncthreads();
    const int row = blockIdx.y, lane = threadIdx.x & 31;
    const float* r = x + (size_t)row * n;
    const uint32_t b1 = sel ? sel[row * 2] : 0;
    for (int i0 = blockIdx.x * blockDim.x + (threadIdx.x & ~31); i0 < n; i0 += gridDim.x * blockDim.x) {
        const int i = i0 + lane;
        int bin = -1;
        if (i < n) {
            const uint32_t key = okey(r[i]);
            if (!sel)
                bin = (int)(key >> (32 - CAND_BITS));
            else if (key >> (32 - CAND_BITS) == b1)
                bin = (int)((key >> (32 - 2 * CAND_BITS)) & (CAND_BINS - 1));
        }
        const unsigned same = __match_any_sync(0xffffffffu, bin);
        if (bin >= 0 && lane == __ffs(same) - 1)
            atomicAdd(&h[bin], (uint32_t)__popc(same));
    }
    __syncthreads();
    uint32_t* g = hist + (size_t)row * CAND_BINS;
    for (int i = threadIdx.x; i < CAND_BINS; i += blockDim.x)
        if (h[i])
            atomicAdd(&g[i], h[i]);
}

// per row (256 threads, each 8 bins from the top down), the highest bin whose count with the bins above it reaches k:
// level 0 into sel (the bin, the count above it), level 1 the key threshold into thr (and the gather's count reset); the
// histogram cleared for the next level
__global__ void k_cand_thr(uint32_t* hist, int k, uint32_t* sel, uint32_t* thr, int* count, int level) {
    constexpr int PER = CAND_BINS / 256;
    __shared__ uint32_t sum[256];
    uint32_t* g = hist + (size_t)blockIdx.x * CAND_BINS;
    const int t = threadIdx.x, top = CAND_BINS - 1 - t * PER;   // this thread's bins: top, top - 1 ..
    uint32_t c[PER], own = 0;
#pragma unroll
    for (int j = 0; j < PER; j++)
        own += c[j] = g[top - j];
    sum[t] = own;
    __syncthreads();
    for (int o = 1; o < 256; o *= 2) {   // inclusive scan from the top
        const uint32_t v = t >= o ? sum[t - o] : 0;
        __syncthreads();
        sum[t] += v;
        __syncthreads();
    }

    const uint32_t want = level ? (uint32_t)k - sel[blockIdx.x * 2 + 1] : (uint32_t)k;
    uint32_t above = sum[t] - own;
    const bool last = t == 255;   // the bottom bins: bin 0 when the row holds fewer than want
    if ((above < want && sum[t] >= want) || (last && sum[t] < want)) {
        int b = top - PER + 1;
        for (int j = 0; j < PER; j++) {
            if (above + c[j] >= want) {
                b = top - j;
                break;
            }
            above += c[j];
        }
        if (!level) {
            sel[blockIdx.x * 2] = (uint32_t)b;
            sel[blockIdx.x * 2 + 1] = above;
        } else {
            thr[blockIdx.x] = sel[blockIdx.x * 2] << (32 - CAND_BITS) | (uint32_t)b << (32 - 2 * CAND_BITS);
            count[blockIdx.x] = 0;
        }
    }

    __syncthreads();
#pragma unroll
    for (int j = 0; j < PER; j++)
        g[top - j] = 0;
}

__global__ void k_cand_gather(const float* x, int n, const uint32_t* thr, int cap, float* val, int* idx, int* count) {
    const int row = blockIdx.y;
    const float* r = x + (size_t)row * n;
    const uint32_t t = thr[row];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = r[i];
        if (okey(v) >= t) {
            const int p = atomicAdd(&count[row], 1);
            if (p < cap) {
                val[(size_t)row * cap + p] = v;
                idx[(size_t)row * cap + p] = i;
            }
        }
    }
}

void op_sample_cand(const float* x, int rows, int n, int k, uint32_t* hist, uint32_t* sel, int cap, float* val, int* idx, int* count,
                    cudaStream_t st) {
    if (rows <= 0)
        return;
    uint32_t* thr = sel + 2 * rows;
    cu_launch(k_cand_hist, dim3(CB, rows), 256, 0, st, x, n, hist, (const uint32_t*)nullptr);
    cu_launch(k_cand_thr, rows, 256, 0, st, hist, k, sel, thr, count, 0);
    cu_launch(k_cand_hist, dim3(CB, rows), 256, 0, st, x, n, hist, (const uint32_t*)sel);
    cu_launch(k_cand_thr, rows, 256, 0, st, hist, k, sel, thr, count, 1);
    cu_launch(k_cand_gather, dim3(CB, rows), 256, 0, st, x, n, (const uint32_t*)thr, cap, val, idx, count);
}

// transfer formats: f32 <-> f16 / bf16
__global__ void k_to_half(const float* x, uint16_t* y, size_t n, int bf) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = bf ? __bfloat16_as_ushort(__float2bfloat16(x[i])) : __half_as_ushort(__float2half(x[i]));
}

__global__ void k_from_half(const uint16_t* x, float* y, size_t n, int bf) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = bf ? __uint_as_float((uint32_t)x[i] << 16) : __half2float(__ushort_as_half(x[i]));
}

void op_to_half(const float* x, uint16_t* y, size_t n, int bf, cudaStream_t st) {
    cu_launch(k_to_half, blocks(n, 256), 256, 0, st, x, y, n, bf);
}

void op_from_half(const uint16_t* x, float* y, size_t n, int bf, cudaStream_t st) {
    cu_launch(k_from_half, blocks(n, 256), 256, 0, st, x, y, n, bf);
}

// ---- FFN: the shared expert, routing, the resident experts, the combine

__global__ void k_swiglu(float* g, const float* u, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        g[i] = g[i] * sigm(g[i]) * u[i];
}

void op_swiglu(float* g, const float* u, size_t n, cudaStream_t st) {
    cu_launch(k_swiglu, blocks(n, 256), 256, 0, st, g, u, n);
}

// element i of the rows' sum of CPU, GPU and shared experts
template <int D, int YT>
__device__ __forceinline__ float moe_sum(size_t i, const void* yr, const int* nmiss, const float* yg, const float* ys, const float* gs) {
    float r = 0.f;
    if (*nmiss) {
        if (YT == 0) {
            r = __ldcv((const float*)yr + i);
        } else {
            const uint16_t h = __ldcv((const unsigned short*)yr + i);
            r = YT == 2 ? __uint_as_float((uint32_t)h << 16) : __half2float(__ushort_as_half(h));
        }
    }

    return r + (yg ? yg[i] : 0.f) + sigm(gs[i / D]) * ys[i];
}

template <class S, int YT, bool RESIDUAL> __global__ void k_moe_combine(float* y, const void* yr, const int* nmiss, const float* yg,
                                                                        const float* ys, const float* gs, int T, float* R, const float* s) {
    constexpr int D = S::D;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D)
        return;

    const float v = moe_sum<D, YT>(i, yr, nmiss, yg, ys, gs);
    if constexpr (RESIDUAL) {
        constexpr int NB = S::NB, DR = S::DR;
        const size_t t = i / D, d = i % D;
        for (int c = 0; c < NB; c++)
            R[t * DR + c * D + d] += s[t * NB + c] * v;
    } else
        y[i] = v;
}

template <class S, int YT> __global__ void k_moe_combine_edit(const void* yr, const int* nmiss, const float* yg, const float* ys,
                                                             const float* gs, float* R, const float* s, const float* b, int k) {
    constexpr int D = S::D, NB = S::NB, DR = S::DR;
    const size_t t = blockIdx.x;
    const auto write = [&](int d, float v) {
        for (int c = 0; c < NB; c++)
            R[t * DR + c * D + d] += s[t * NB + c] * v;
    };
    edit_row<D>(b, k, D, [&](int d) { return moe_sum<D, YT>(t * D + d, yr, nmiss, yg, ys, gs); }, write);
}

template <class S, int YT> static void moe_combine(float* y, const void* yr, const int* nmiss, const float* yg, const float* ys,
                                                   const float* gs, int T, cudaStream_t st, float* R, const float* s, const Edit& e) {
    const unsigned g = blocks((size_t)T * S::D, 256);
    if (R && e.on())
        cu_launch((k_moe_combine_edit<S, YT>), T, EDIT_BLOCK, 0, st, yr, nmiss, yg, ys, gs, R, s, e.b, e.k);
    else if (R)
        cu_launch((k_moe_combine<S, YT, true>), g, 256, 0, st, y, yr, nmiss, yg, ys, gs, T, R, s);
    else
        cu_launch((k_moe_combine<S, YT, false>), g, 256, 0, st, y, yr, nmiss, yg, ys, gs, T, R, s);
}

template <class S> void op_moe_combine(float* y, const void* yr, int yrt, const int* nmiss, const float* yg, const float* ys,
                                       const float* gs, int T, cudaStream_t st, float* R, const float* s, const Edit& e) {
    if (yrt == 1)
        moe_combine<S, 1>(y, yr, nmiss, yg, ys, gs, T, st, R, s, e);
    else if (yrt == 2)
        moe_combine<S, 2>(y, yr, nmiss, yg, ys, gs, T, st, R, s, e);
    else
        moe_combine<S, 0>(y, yr, nmiss, yg, ys, gs, T, st, R, s, e);
}

// one warp per token: top MK of NE (ties to the lower index), softmax over them
template <class S> __device__ void topk(const float* lg, int T, int* ids, float* wts) {
    constexpr int NE = S::NE, MK = S::TOPK;
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T)
        return;

    float v[NE / 32], top[MK];
    int ix[MK];
    for (int j = 0; j < NE / 32; j++)
        v[j] = rankable(lg[(size_t)t * NE + j * 32 + lane]);
    for (int k = 0; k < MK; k++) {
        float bv = -INFINITY;
        int bi = 1 << 30;
        for (int j = 0; j < NE / 32; j++) {
            if (v[j] > bv) {
                bv = v[j];
                bi = j * 32 + lane;
            }
        }

        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }

        top[k] = bv;
        ix[k] = bi;
        if ((bi & 31) == lane)
            v[bi >> 5] = -INFINITY;
    }

    if (lane == 0) {
        float w[MK], s = 0;
        for (int k = 0; k < MK; k++)
            s += w[k] = expf(top[k] - top[0]);
        for (int k = 0; k < MK; k++) {
            ids[t * MK + k] = ix[k];
            wts[t * MK + k] = w[k] / s;
        }
    }
}

template <class S> __global__ void k_topk(const float* lg, int T, int* ids, float* wts) {
    topk<S>(lg, T, ids, wts);
}

template <class S> void op_topk(const float* lg, int T, int* ids, float* wts, cudaStream_t st) {
    cu_launch(k_topk<S>, blocks((size_t)T * 32, 128), 128, 0, st, lg, T, ids, wts);
}

// one block of NE: groups of resident experts (ascending expert id), their rows (token ids), pos per assignment (-1: not resident)
template <class S>
__device__ void moe_plan(const int* ids, const int* slot, int n, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss) {
    constexpr int NE = S::NE, MK = S::TOPK;
    __shared__ int cnt[NE], sc[NE], base[NE], miss;
    const int e = threadIdx.x;
    cnt[e] = 0;
    if (!e)
        miss = 0;
    __syncthreads();
    for (int i = e; i < n; i += NE) {
        if (slot[ids[i]] >= 0)
            atomicAdd(&cnt[ids[i]], 1);
        else
            atomicAdd(&miss, 1);
    }

    __syncthreads();
    if (!e)
        *nmiss = miss;
    sc[e] = cnt[e] * 1024 + (cnt[e] > 0);   // inclusive scan of (rows, groups) packed
    __syncthreads();
    for (int o = 1; o < NE; o <<= 1) {
        const int v = e >= o ? sc[e - o] : 0;
        __syncthreads();
        sc[e] += v;
        __syncthreads();
    }

    const int ex = sc[e] - cnt[e] * 1024 - (cnt[e] > 0), g = ex & 1023, o = ex >> 10;
    base[e] = o;
    if (cnt[e]) {
        gslot[g] = slot[e];
        off[g] = o;
    }

    if (e == NE - 1) {
        *ng = sc[e] & 1023;
        off[sc[e] & 1023] = sc[e] >> 10;
    }

    __syncthreads();
    // each group's rows in token order: k_gemv_g's passes of 8 make a row's bits depend on its place in the group, so
    // it is the same place in every run
    if (cnt[e])
        for (int i = 0, p = base[e]; i < n; i++)
            if (ids[i] == e) {
                rows[p] = i / MK;
                pos[i] = p++;
            }
    for (int i = e; i < n; i += NE)
        if (slot[ids[i]] < 0)
            pos[i] = -1;
}

template <class S>
__global__ void k_moe_plan(const int* ids, const int* slot, int n, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss) {
    moe_plan<S>(ids, slot, n, ng, gslot, off, rows, pos, nmiss);
}

template <class S>
void op_moe_plan(const int* ids, const int* slot, int T, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss, cudaStream_t st) {
    cu_launch(k_moe_plan<S>, 1, S::NE, 0, st, ids, slot, T * S::TOPK, ng, gslot, off, rows, pos, nmiss);
}

template <class S> __global__ void k_route(const float* lg, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
                                           int* rows, int* pos, int* nmiss) {
    topk<S>(lg, T, ids, wts);
    __syncthreads();
    moe_plan<S>(ids, slot, T * S::TOPK, ng, gslot, off, rows, pos, nmiss);
}

// k_route for one token in one warp: its MK experts are distinct, so each resident one is a group of one row (groups by
// ascending expert id, as moe_plan)
template <class S> __global__ void k_route1(const float* lg, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
                                            int* rows, int* pos, int* nmiss) {
    constexpr int NE = S::NE, MK = S::TOPK;
    const int lane = threadIdx.x;
    float v[NE / 32], top[MK];
    int ix[MK];
    for (int j = 0; j < NE / 32; j++)
        v[j] = rankable(lg[j * 32 + lane]);
    for (int k = 0; k < MK; k++) {   // as topk: every lane ends with the same top / ix
        float bv = -INFINITY;
        int bi = 1 << 30;
        for (int j = 0; j < NE / 32; j++) {
            if (v[j] > bv) {
                bv = v[j];
                bi = j * 32 + lane;
            }
        }

        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }

        top[k] = bv;
        ix[k] = bi;
        if ((bi & 31) == lane)
            v[bi >> 5] = -INFINITY;
    }

    float w[MK], s = 0;
    for (int k = 0; k < MK; k++)
        s += w[k] = expf(top[k] - top[0]);
    int e = 0, sl = -1;
    float wk = 0;
    for (int k = 0; k < MK; k++)
        if (k == lane) {
            e = ix[k];
            wk = w[k];
        }
    if (lane < MK)
        sl = slot[e];
    const unsigned res = __ballot_sync(0xffffffffu, lane < MK && sl >= 0);
    int g = 0;   // resident experts with a lower id
    for (int k = 0; k < MK; k++)
        g += ((res >> k) & 1) && ix[k] < e;
    if (lane < MK) {
        ids[lane] = e;
        wts[lane] = wk / s;
        pos[lane] = sl >= 0 ? g : -1;
        if (sl >= 0) {
            gslot[g] = sl;
            off[g] = g;
            rows[g] = 0;
        }
    }

    if (!lane) {
        *ng = __popc(res);
        off[__popc(res)] = __popc(res);
        *nmiss = MK - __popc(res);
    }
}

template <class S> void op_route(const float* lg, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off, int* rows,
                                 int* pos, int* nmiss, cudaStream_t st) {
    if (T == 1)
        cu_launch(k_route1<S>, 1, 32, 0, st, lg, ids, wts, slot, ng, gslot, off, rows, pos, nmiss);
    else if (T <= 4)
        cu_launch(k_route<S>, 1, S::NE, 0, st, lg, T, ids, wts, slot, ng, gslot, off, rows, pos, nmiss);
    else {
        op_topk<S>(lg, T, ids, wts, st);
        op_moe_plan<S>(ids, slot, T, ng, gslot, off, rows, pos, nmiss, st);
    }
}

template <class S> __global__ void k_swiglu_rows(const float* gu, float* h, size_t n) {
    constexpr int FF = S::FF;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gu[i / FF * 2 * FF + i % FF], u = gu[i / FF * 2 * FF + FF + i % FF];
        h[i] = g * sigm(g) * u;
    }
}

template <class S> void op_swiglu_rows(const float* gu, float* h, int rows, cudaStream_t st) {
    cu_launch(k_swiglu_rows<S>, blocks((size_t)rows * S::FF, 256), 256, 0, st, gu, h, (size_t)rows * S::FF);
}

template <class S> __global__ void k_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T) {
    constexpr int D = S::D, MK = S::TOPK;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D)
        return;

    const int t = (int)(i / D), d = (int)(i % D);
    float s = 0;
    for (int k = 0; k < MK; k++) {
        const int p = pos[t * MK + k];
        if (p >= 0)
            s += wts[t * MK + k] * yd[(size_t)p * D + d];
    }

    yg[i] = s;
}

template <class S> void op_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st) {
    cu_launch(k_moe_gather<S>, blocks((size_t)T * S::D, 256), 256, 0, st, yd, pos, wts, yg, T);
}

// ---- the n-gram branch

// one block per (token, branch)
template <class S> __global__ void k_ple_gate(const float* R, const float* kk, const float* v, const float* nq, const float* nk,
                                              const float* nc, float* vt, float* u, float eps) {
    constexpr int D = S::D, NB = S::NB, DR = S::DR;
    const int t = blockIdx.x / NB, c = blockIdx.x % NB;
    const float* r = R + (size_t)t * DR + c * D;
    const float* k = kk + (size_t)t * DR + c * D;
    const float* vv = v + (size_t)t * D;
    float sr = 0, sk = 0, dt = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sr += r[i] * r[i];
        sk += k[i] * k[i];
        dt += r[i] * nq[c * D + i] * k[i] * nk[c * D + i];
    }

    sr = block_sum(sr);
    sk = block_sum(sk);
    dt = block_sum(dt);
    const float s = dt * rsqrtf(sr / D + eps) * rsqrtf(sk / D + eps) * rsqrtf((float)D);
    const float al = sigm(copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s));
    float* o = vt + (size_t)t * DR + c * D;
    float sv = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        o[i] = al * vv[i];
        sv += o[i] * o[i];
    }

    sv = block_sum(sv);
    const float rv = rsqrtf(sv / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        u[(size_t)t * DR + c * D + i] = o[i] * rv * nc[c * D + i];
}

template <class S> void op_ple_gate(const float* R, const float* kk, const float* v, const float* nq, const float* nk, const float* nc,
                                    float* vt, float* u, int T, float eps, cudaStream_t st) {
    cu_launch(k_ple_gate<S>, T * S::NB, 256, 0, st, R, kk, v, nq, nk, nc, vt, u, eps);
}

// taps at p-9, p-6, p-3, p; hist holds the previous 9 inputs per channel, oldest first
template <class S>
__global__ void k_ple_conv(float* R, const float* vt, const float* u, float* hist, size_t hstride, const void* w, bool f32, const Meta* m) {
    constexpr int DR = S::DR;
    const int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
    if (c >= DR || s >= m->nseg)
        return;

    float* const all = hist;   // every buffer: the checkpoints' histories
    hist += sbase(m, s, hstride, 0);
    float r[9];
#pragma unroll
    for (int i = 0; i < 9; i++)
        r[i] = hist[(size_t)i * DR + c];
    float wc[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        wc[i] = f32 ? ((const float*)w)[c * 4 + i] : __half2float(((const __half*)w)[c * 4 + i]);
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int t = m->s0[s], te = t + m->sn[s]; t < te; t++) {
        const float cur = u[(size_t)t * DR + c], o = w0 * r[0] + w1 * r[3] + w2 * r[6] + w3 * cur;
        R[(size_t)t * DR + c] += o * sigm(o) + vt[(size_t)t * DR + c];
#pragma unroll
        for (int i = 0; i < 8; i++)
            r[i] = r[i + 1];
        r[8] = cur;
        if (const int k = ckpt_ahead(m, s, t)) {
            float* ck = all + sbase(m, s, hstride, k);
#pragma unroll
            for (int i = 0; i < 9; i++)
                ck[(size_t)i * DR + c] = r[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 9; i++)
        hist[(size_t)i * DR + c] = r[i];
}

template <class S> void op_ple_conv(float* R, const float* vt, const float* u, float* hist, size_t hstride, const void* w, bool f32, int T,
                                    const Meta* m, cudaStream_t st) {
    cu_launch(k_ple_conv<S>, dim3(blocks(S::DR, 256), segs(T)), 256, 0, st, R, vt, u, hist, hstride, w, f32, m);
}

// the shaped ops of each QFN-architecture model
#define QFN_OPS(S)                                                                                                                         \
    template void op_gr_mix<S>(const float*, const float*, float*, int, cudaStream_t, float*);                                             \
    template void op_gr_down<S>(const float*, const float*, const void*, const void*, float, float*, int8_t*, float*, float*, float*, int, \
                                cudaStream_t);                                                                                             \
    template void op_gr_up<S>(const void*, const float*, const float*, float*, int, cudaStream_t);                                         \
    template void op_gr_inject<S>(float*, int, cudaStream_t);                                                                              \
    template void op_gr_write<S>(float*, const float*, const float*, int, cudaStream_t, const Edit&);                                      \
    template void op_add_streams<S>(float*, const float*, int, cudaStream_t);                                                              \
    template void op_moe_combine<S>(float*, const void*, int, const int*, const float*, const float*, const float*, int, cudaStream_t,     \
                                    float*, const float*, const Edit&);                                                                    \
    template void op_topk<S>(const float*, int, int*, float*, cudaStream_t);                                                               \
    template void op_moe_plan<S>(const int*, const int*, int, int*, int*, int*, int*, int*, int*, cudaStream_t);                           \
    template void op_route<S>(const float*, int, int*, float*, const int*, int*, int*, int*, int*, int*, int*, cudaStream_t);              \
    template void op_swiglu_rows<S>(const float*, float*, int, cudaStream_t);                                                              \
    template void op_moe_gather<S>(const float*, const int*, const float*, float*, int, cudaStream_t);                                     \
    template void op_ple_gate<S>(const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, int,  \
                                 float, cudaStream_t);                                                                                     \
    template void op_ple_conv<S>(float*, const float*, const float*, float*, size_t, const void*, bool, int, const Meta*, cudaStream_t);
QFN_OPS(qfn::Flash)
QFN_OPS(qfn::A3B)

// ---- the vision encoder: f16 activations between its ops, f32 sums and the residual

__device__ __forceinline__ float gelu_tanh(float v) {
    return 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
}

__device__ __forceinline__ float gelu_erf(float v) {
    return 0.5f * v * (1.f + erff(v * 0.70710678f));
}

// tensor-core pieces: async 16-byte copies, ldmatrix, mma m16n8k16 (f16 in, f32 sums)
__device__ __forceinline__ uint32_t sptr(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sptr(s)), "l"(g));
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
__device__ __forceinline__ void ldsm2t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(sptr(p)));
}
// c (16 x 8) += a (16 x 16, row major) b (16 x 8, column major)
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// c (16 x 8) += a (16 x 8, row major) b (8 x 8, column major)
__device__ __forceinline__ void mma8(float* c, const uint32_t* a, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b));
}
__device__ __forceinline__ uint32_t h2u(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*)&h;
}

// a block of 256 per row, the row (n <= 1280) in registers
__global__ void __launch_bounds__(256) k_layernorm(const float* x, __half* y, const float* w, const float* b, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * n;
    __half* yr = y + (size_t)blockIdx.x * n;
    float v[5], s = 0, q = 0;
#pragma unroll
    for (int k = 0; k < 5; k++) {
        const int i = threadIdx.x + k * 256;
        v[k] = i < n ? xr[i] : 0.f;
        s += v[k];
    }

    const float mean = block_sum(s) / n;
#pragma unroll
    for (int k = 0; k < 5; k++)
        if (threadIdx.x + k * 256 < n)
            q += (v[k] - mean) * (v[k] - mean);
    const float r = rsqrtf(block_sum(q) / n + eps);
#pragma unroll
    for (int k = 0; k < 5; k++) {
        const int i = threadIdx.x + k * 256;
        if (i < n)
            yr[i] = __float2half((v[k] - mean) * r * w[i] + b[i]);
    }
}

void op_layernorm(const float* x, void* y, const float* w, const float* b, int rows, int n, float eps, cudaStream_t st) {
    k_layernorm<<<rows, 256, 0, st>>>(x, (__half*)y, w, b, n, eps);
}

__global__ void k_f16_from_bf16(uint16_t* p, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        p[i] = __half_as_ushort(__float2half(__uint_as_float((uint32_t)p[i] << 16)));
}

void op_f16_from_bf16(void* p, size_t n, cudaStream_t st) {
    k_f16_from_bf16<<<blocks(n, 256), 256, 0, st>>>((uint16_t*)p, n);
}

// patch i of a py x px grid in merge order: its row and column
__device__ __forceinline__ void vis_at(int i, int px, int& y, int& x) {
    const int g = i / 4, r = i % 4, gx = px / 2;
    y = g / gx * 2 + r / 2;
    x = g % gx * 2 + r % 2;
}

// Y = X W^T + b: a block of 4 warps per 64 x 64 tile, a warp per 32 x 32 (measured best at every size: more blocks an
// SM, and no half-empty last round of big tiles); HST stages of HBK k in shared memory, the
// 16-byte chunks of a row swizzled by its row (conflict-free ldmatrix without padding)
constexpr int HB = 64, HBK = 32, HST = 3;

template <int EPI> __global__ void __launch_bounds__(128)
    k_hgemm(const __half* X, const __half* W, const float* bias, void* Y, int M, int N, int K, int px) {
    __shared__ __align__(16) __half As[HST * HB * HBK], Bs[HST * HB * HBK];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, wm = wid >> 1, wn = wid & 1;
    const int m0 = blockIdx.y * HB, n0 = blockIdx.x * HB, KT = K / HBK;
    auto load = [&](int s, int kt) {
        const int k0 = kt * HBK;
        for (int i = tid; i < HB * 4; i += 128) {
            const int r = i >> 2, c = i & 3, o = (s * HB + r) * HBK + ((c ^ (r >> 1 & 3)) << 3);
            cp16(As + o, X + (size_t)min(m0 + r, M - 1) * K + k0 + c * 8);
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
                if (r >= M)
                    continue;

                float v0 = acc[i][j][2 * hh] + b0, v1 = acc[i][j][2 * hh + 1] + b1;
                const size_t o = (size_t)r * N + c;
                if (EPI == 0) {
                    *(float2*)((float*)Y + o) = make_float2(v0, v1);
                } else if (EPI == 1) {
                    float2* p = (float2*)((float*)Y + o);
                    const float2 y = *p;
                    *p = make_float2(y.x + v0, y.y + v1);
                } else {
                    if (EPI == 3) {
                        v0 = gelu_tanh(v0);
                        v1 = gelu_tanh(v1);
                    }

                    if (EPI == 5) {
                        v0 = gelu_erf(v0);
                        v1 = gelu_erf(v1);
                    }

                    if (EPI == 6 && c < 2 * 1024) {   // Inkling's q and k: columns 2i, 2i + 1 of a head of 64 a pair
                        const int i = c % 64 / 2, p = r ? (i < 16 ? (r - 1) % px : (r - 1) / px) + 1 : 0;
                        float sn, cs;
                        sincosf(p * powf(powf(10000.f, -2.f / 32), (float)(i % 16)), &sn, &cs);
                        const float a0 = v0;
                        v0 = a0 * cs - v1 * sn;
                        v1 = a0 * sn + v1 * cs;
                    }

                    if (EPI == 4 && c < 2 * 1152) {   // q and k: columns 2i, 2i + 1 of a head are its rotary pair (i, i + 36)
                        int py, pxx;
                        vis_at(r, px, py, pxx);
                        const int i = c % 72 / 2, p = i < 18 ? py : pxx, k = i < 18 ? i : i - 18;
                        float sn, cs;
                        sincosf(p * powf(10000.f, -2.f * k / 36), &sn, &cs);
                        const float a0 = v0;
                        v0 = a0 * cs - v1 * sn;
                        v1 = a0 * sn + v1 * cs;
                    }

                    *(__half2*)((__half*)Y + o) = __floats2half2_rn(v0, v1);
                }
            }
        }
}

void op_hgemm(const void* X, const void* W, const float* b, void* Y, int M, int N, int K, int epi, int px, cudaStream_t st) {
    const dim3 grid(N / HB, blocks(M, HB));
    const __half *x = (const __half*)X, *w = (const __half*)W;
    if (epi == 0)
        k_hgemm<0><<<grid, 128, 0, st>>>(x, w, b, Y, M, N, K, px);
    else if (epi == 1)
        k_hgemm<1><<<grid, 128, 0, st>>>(x, w, b, Y, M, N, K, px);
    else if (epi == 2)
        k_hgemm<2><<<grid, 128, 0, st>>>(x, w, b, Y, M, N, K, px);
    else if (epi == 3)
        k_hgemm<3><<<grid, 128, 0, st>>>(x, w, b, Y, M, N, K, px);
    else if (epi == 4)
        k_hgemm<4><<<grid, 128, 0, st>>>(x, w, b, Y, M, N, K, px);
    else if (epi == 5)
        k_hgemm<5><<<grid, 128, 0, st>>>(x, w, b, Y, M, N, K, px);
    else
        k_hgemm<6><<<grid, 128, 0, st>>>(x, w, b, Y, M, N, K, px);
}

// a block per patch, a thread per value (written twice: for the two halves of the split weights)
__global__ void k_vis_patches(const uint8_t* img, int w, __half* out) {
    int y, x;
    vis_at(blockIdx.x, w / 16, y, x);
    for (int f = threadIdx.x; f < 768; f += blockDim.x) {
        const int c = f / 256, ky = f / 16 % 16, kx = f % 16;
        const __half v = __float2half((img[((size_t)(y * 16 + ky) * w + x * 16 + kx) * 3 + c] / 255.f - 0.5f) / 0.5f);
        out[(size_t)blockIdx.x * 1536 + f] = v;
        out[(size_t)blockIdx.x * 1536 + 768 + f] = v;
    }
}

void op_vis_patches(const uint8_t* img, int h, int w, void* out, cudaStream_t st) {
    k_vis_patches<<<(h / 16) * (w / 16), 256, 0, st>>>(img, w, (__half*)out);
}

// as ggml_interpolate (bilinear, corners aligned): source coordinate i / sf
__global__ void k_vis_pos(const float* table, int side, int py, int px, float* X, int n) {
    int y, x;
    vis_at(blockIdx.x, px, y, x);
    const float sx = px > 1 ? (float)(px - 1) / (side - 1) : (float)px / side;
    const float sy = py > 1 ? (float)(py - 1) / (side - 1) : (float)py / side;
    const float fx = x / sx, fy = y / sy;
    const int x0 = min(max((int)floorf(fx), 0), side - 1), x1 = min(max((int)floorf(fx) + 1, 0), side - 1);
    const int y0 = min(max((int)floorf(fy), 0), side - 1), y1 = min(max((int)floorf(fy) + 1, 0), side - 1);
    const float dx = fminf(fmaxf(fx - x0, 0.f), 1.f), dy = fminf(fmaxf(fy - y0, 0.f), 1.f);
    const float *a = table + (size_t)(y0 * side + x0) * n, *b = table + (size_t)(y0 * side + x1) * n;
    const float *c = table + (size_t)(y1 * side + x0) * n, *d = table + (size_t)(y1 * side + x1) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        X[(size_t)blockIdx.x * n + i] += a[i] * (1 - dx) * (1 - dy) + b[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy;
}

void op_vis_pos(const float* table, int side, int py, int px, float* X, int n, cudaStream_t st) {
    k_vis_pos<<<py * px, 256, 0, st>>>(table, side, py, px, X, n);
}

// flash attention on the tensor cores: a block per 64 queries of a head, a warp per 16 of them; 64-key tiles of K and
// V in shared memory (rows of AL halves: conflict-free ldmatrix), the next tile's keys loading during the softmax and
// P V, its values during the next q.k. q.k: four k16 steps (and with heads of 72 a k8 step) over the head; 16 heads of
// HD (Qwen's encoder 72, DeepSeek's 64)
constexpr int AQ = 64, AK = 64, AL = 88;

template <int HD> __global__ void __launch_bounds__(128) k_vis_attn(const __half* qkv, __half* out, int n) {
    constexpr int D = 16 * HD, W = 3 * D, NC = HD / 8;   // the width, a row of q | k | v, a head's 16-byte chunks
    __shared__ __align__(16) __half Ks[AK * AL], Vs[AK * AL];   // Vs holds the queries first
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, h = blockIdx.y, q0 = blockIdx.x * AQ;
    const int g = lane >> 2, t = lane & 3;
    auto load = [&](__half* s, int r0, int part) {   // 64 rows of the head's q, k or v: NC x 16 bytes each
        for (int i = tid; i < 64 * NC; i += 128) {
            const int r = i / NC, c = (i % NC) * 8;
            cp16(s + r * AL + c, qkv + (size_t)min(r0 + r, n - 1) * W + part * D + h * HD + c);
        }
    };

    load(Vs, q0, 0);
    cp_commit();
    load(Ks, 0, 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    uint32_t qf[5][4];   // the warp's 16 queries (the last step's second half unused)
#pragma unroll
    for (int k = 0; k < (HD > 64 ? 5 : 4); k++)
        ldsm4(qf[k], Vs + (wid * 16 + (lane & 15)) * AL + k * 16 + (lane >> 4) * 8);
    __syncthreads();
    load(Vs, 0, 2);
    cp_commit();
    const float sc = rsqrtf((float)HD) * 1.44269504f;                  // and log2 e, for exp2f
    float o[NC][4] = {}, mx[2] = { -1e30f, -1e30f }, l[2] = { 0, 0 };   // rows g and g + 8
    const __half* kp = Ks + ((lane >> 4) * 8 + (lane & 7)) * AL + ((lane >> 3) & 1) * 8;
    const __half* vp = Vs + ((lane & 7) + ((lane >> 3) & 1) * 8) * AL + (lane >> 4) * 8;
    for (int j0 = 0; j0 < n; j0 += AK) {
        cp_wait<1>();   // this tile's keys
        __syncthreads();
        float s[8][4] = {};
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                uint32_t r[4];
                ldsm4(r, kp + j * 8 * AL + k * 16);
                mma(s[j], qf[k], r);
                mma(s[j + 1], qf[k], r + 2);
            }
        if constexpr (HD > 64) {
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                uint32_t r[4];
                ldsm4(r, kp + j * 8 * AL + 64);
                mma8(s[j], qf[4], r[0]);
                mma8(s[j + 1], qf[4], r[2]);
            }
        }

        __syncthreads();
        if (j0 + AK < n)
            load(Ks, j0 + AK, 1);
        cp_commit();
        float m2[2] = { mx[0], mx[1] };
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                s[j][e] = j0 + j * 8 + 2 * t + (e & 1) < n ? s[j][e] * sc : -1e30f;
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
        for (int k = 0; k < 4; k++) {
#pragma unroll
            for (int d = 0; d < 8; d += 2) {
                uint32_t r[4];
                ldsm4t(r, vp + k * 16 * AL + d * 8);
                mma(o[d], pf[k], r);
                mma(o[d + 1], pf[k], r + 2);
            }

            if constexpr (HD > 64) {
                uint32_t r[2];
                ldsm2t(r, vp + k * 16 * AL + 64 - (lane >> 4) * 8);
                mma(o[8], pf[k], r);
            }
        }

        __syncthreads();
        if (j0 + AK < n)
            load(Vs, j0 + AK, 2);
        cp_commit();
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] += __shfl_xor_sync(~0u, l[r], 1);
        l[r] += __shfl_xor_sync(~0u, l[r], 2);
        l[r] = 1.f / l[r];
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int q = q0 + wid * 16 + g + r * 8;
        if (q >= n)
            continue;

        __half* orow = out + (size_t)q * D + h * HD + 2 * t;
#pragma unroll
        for (int d = 0; d < NC; d++)
            *(__half2*)(orow + d * 8) = __floats2half2_rn(o[d][2 * r] * l[r], o[d][2 * r + 1] * l[r]);
    }
}

void op_vis_attn(const void* qkv, void* out, int n, int heads, int hd, cudaStream_t st) {
    if (hd == 64)
        k_vis_attn<64><<<dim3(blocks(n, AQ), heads), 128, 0, st>>>((const __half*)qkv, (__half*)out, n);
    else
        k_vis_attn<72><<<dim3(blocks(n, AQ), heads), 128, 0, st>>>((const __half*)qkv, (__half*)out, n);
}

// n (address, value) pairs (p, in mapped host memory): *address = value; the expert promotions' slot-map patches
__global__ void k_patch(const int64_t* p, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        *(int*)p[2 * i] = (int)p[2 * i + 1];
}

void op_patch(const int64_t* p, int n, cudaStream_t st) {
    if (n > 0)
        k_patch<<<(n + 127) / 128, 128, 0, st>>>(p, n);
}
