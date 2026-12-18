// GPU ops of Mistral 5 Nano (rt/m5n_ops.h). Straightforward kernels: correctness first, tuned later.
#include "m5n_ops.h"
#include "../cuda/launch.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfloat>

namespace {

constexpr int D = 3072, NR = 3;                      // stream width, streams
constexpr int GH = 24, GK = 128, GV = 64, GN = 3;    // GDP heads, k and v head sizes, Householder steps a token
constexpr int AH = 16, AD = 256, IH = 4, ID = 128;   // MQA heads, head size; indexer heads, size
constexpr int ITOP = 2048;                           // positions a query keeps once it sees more
constexpr int NE = 512, MK = 10, DL = 768;           // experts, experts a token, latent width
constexpr size_t PE = M5N_PAGE, OI = (size_t)KP * 2 * AD;   // a layer's page, its index keys (elements)

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ float rankable(float x) {
    return fmaxf(x, -FLT_MAX);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void quant32_warp(float val, size_t idx, int8_t* aq, float* as) {
    float amax = fabsf(val);
    for (int o = 16; o; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float s = amax / 127.0f;
    aq[idx] = (int8_t)(s > 0.f ? __float2int_rn(val / s) : 0);
    if ((threadIdx.x & 31) == 0)
        as[idx >> 5] = s;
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

// c (16 x 8) += a (16 x 16, row major) b (16 x 8, column major): f16 in, f32 sums
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t h2(__half a, __half b) {
    const __half2 h = __halves2half2(a, b);
    return *(const uint32_t*)&h;
}

// the exclusive prefix sum over the block's threads, in each thread; the total in *tot
__device__ int block_scan(int v, int* tot) {
    __shared__ int s[33];
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (l >= o)
            x += y;
    }

    __syncthreads();
    if (l == 31)
        s[w] = x;
    __syncthreads();
    if (!threadIdx.x) {
        int a = 0;
        for (int i = 0; i < nw; i++) {
            const int b = s[i];
            s[i] = a;
            a += b;
        }

        s[32] = a;
    }

    __syncthreads();
    const int r = s[w] + x - v;
    *tot = s[32];
    __syncthreads();
    return r;
}

unsigned blocks(size_t n, int b) {
    return (unsigned)((n + b - 1) / b);
}

unsigned segs(int T) {
    return T < MSX ? T : MSX;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ float e4m3_f(uint32_t b) {
    const uint32_t s = (b & 0x80) << 24, e = b >> 3 & 15, m = b & 7;
    return e ? __uint_as_float(s | (e + 120) << 23 | m << 20) : __uint_as_float(__float_as_uint(m * 0.001953125f) | s);
}
#endif

__device__ __forceinline__ uint8_t f_e4m3(float f) {
    const uint32_t s = __float_as_uint(f) >> 24 & 0x80;
    const float a = fminf(fabsf(f), 448.f);
    if (a < 0.015625f)
        return (uint8_t)(s | __float2int_rn(a * 512.f));   // subnormal (8 rounds up to the first normal)
    uint32_t u = __float_as_uint(a);
    u += 0x7ffff + (u >> 20 & 1);
    return (uint8_t)(s | ((u >> 23) - 120) << 3 | (u >> 20 & 7));
}

__device__ __forceinline__ void stk(void* p, size_t i, int t, float v) {
    if (t == KV_F16)
        ((__half*)p)[i] = __float2half(v);
    else if (t == KV_BF16)
        ((__nv_bfloat16*)p)[i] = __float2bfloat16(v);
    else if (t == KV_E4M3)
        ((uint8_t*)p)[i] = f_e4m3(v);
    else
        ((float*)p)[i] = v;
}

// ---- the wide residual

__global__ void k_read(const float* R, const int* idx, const float* lg, const float* w, float eps, float* out) {
    const int t = blockIdx.x;
    const float* r = R + (size_t)(idx ? idx[t] : t) * NR * D;
    const float c0 = sigm(lg[0]), c1 = sigm(lg[1]), c2 = sigm(lg[2]);
    float y[D / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        y[k] = c0 * r[i] + c1 * r[D + i] + c2 * r[2 * D + i];
        ss += y[k] * y[k];
    }

    float* o = out + (size_t)t * D;
    const float rs = rsqrtf(block_sum(ss) / D + eps);
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        o[i] = y[k] * rs * w[i];
    }
}

__global__ void k_read_q8(const float* R, const int* idx, const float* lg, const float* w, float eps, float* out, int8_t* aq, float* as) {
    const int t = blockIdx.x;
    const float* r = R + (size_t)(idx ? idx[t] : t) * NR * D;
    const float c0 = sigm(lg[0]), c1 = sigm(lg[1]), c2 = sigm(lg[2]);
    float y[D / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        y[k] = c0 * r[i] + c1 * r[D + i] + c2 * r[2 * D + i];
        ss += y[k] * y[k];
    }

    float* o = out ? out + (size_t)t * D : nullptr;
    const float rs = rsqrtf(block_sum(ss) / D + eps);
#pragma unroll 1
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        const float v = y[k] * rs * w[i];
        if (o)
            o[i] = v;
        quant32_warp(v, (size_t)t * D + i, aq, as);
    }
}

__global__ void k_write(float* R, const float* y, const float* y2, const float* wl, const float* rl) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    const size_t i = (size_t)t * D + d;
    const float u = y2 ? y[i] + y2[i] : y[i];
    float* r = R + (size_t)t * NR * D + d;
#pragma unroll
    for (int s = 0; s < NR; s++)
        r[s * D] = (rl ? r[s * D] * (1 - 0.1f * sigm(-rl[s])) : r[s * D]) + 2 * sigm(wl[s]) * u;
}

// ---- gated delta product

// element offset of segment s's recurrent state in buffer (current + ahead) % (its buffers) of its slot (as rt/ops.cu's)
__device__ __forceinline__ size_t sbase(const Meta* m, int s, size_t stride, int ahead) {
    const int slot = m->sslot[s];
    return (sbuf_first(slot, m->n2, m->nc, m->nb) + (m->sbuf[s] + ahead) % sbuf_count(slot, m->n2, m->nc, m->nb)) * stride;
}

// the buffer ahead of the current one that takes the state after token t of segment s (0: not a checkpoint)
__device__ __forceinline__ int ckpt_ahead(const Meta* m, int s, int t) {
    const int k = t - m->s0[s] - m->ckpt[s];
    return m->ckpt[s] >= 0 && k >= 0 && t < m->s0[s] + m->sn[s] - 1 ? k + 1 : 0;
}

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

// a block per (head, 32 of its 64 state columns); 8 groups of 32 threads split the 128 k rows (16 each) and hold their
// 16 x 32 part of the state in registers for the whole segment (as k_kda's). A token: three delta steps and the output,
// each a sum over the groups in its own part of red (one barrier each); its q and k in one half of qk, the next token's
// written to the other meanwhile
constexpr int GJ = 32, GG = 8, GI = GK / GG, QK = GK + GN * GK;

// Fused conv4 + silu over q (24x128), k (72x128), v (72x64) + per-head L2 norm on q and k in one pass:
// 132 blocks of 128 threads (24 q heads, 72 k heads, 36 v chunks of 128) per segment
__global__ void __launch_bounds__(128)
k_gdp_prep(float* q, float* k, float* v, float* tail, size_t tstride, const float* wq, const float* wk, const float* wv, const Meta* m) {
    const int b = blockIdx.x, s = blockIdx.y;
    if (s >= m->nseg)
        return;

    constexpr int GQ = GH * GK, GKW = GH * GN * GK, GVW = GH * GN * GV;
    const int tid = threadIdx.x;
    float* x;
    const float* w;
    size_t toff;
    int C, c;
    bool do_l2;
    if (b < GH) {
        x = q;
        w = wq;
        toff = 0;
        C = GQ;
        c = b * GK + tid;
        do_l2 = true;
    } else if (b < GH + GH * GN) {
        x = k;
        w = wk;
        toff = 3 * GQ;
        C = GKW;
        c = (b - GH) * GK + tid;
        do_l2 = true;
    } else {
        x = v;
        w = wv;
        toff = 3 * (GQ + GKW);
        C = GVW;
        c = (b - GH - GH * GN) * 128 + tid;
        do_l2 = false;
    }

    float* tl = tail + toff + sbase(m, s, tstride, 0);
    float t0 = tl[c], t1 = tl[C + c], t2 = tl[2 * C + c];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = m->s0[s], e = t + m->sn[s]; t < e; t++) {
        const float in = x[(size_t)t * C + c];
        const float o = w0 * t0 + w1 * t1 + w2 * t2 + w3 * in;
        t0 = t1;
        t1 = t2;
        t2 = in;
        float val = o * sigm(o);
        if (do_l2)
            val *= rsqrtf(block_sum(val * val) + 1e-6f);
        x[(size_t)t * C + c] = val;
        if (const int ck = ckpt_ahead(m, s, t)) {
            float* ckp = tail + toff + sbase(m, s, tstride, ck);
            ckp[c] = t0;
            ckp[C + c] = t1;
            ckp[2 * C + c] = t2;
        }
    }

    tl[c] = t0;
    tl[C + c] = t1;
    tl[2 * C + c] = t2;
}

template <int ST>
__global__ void __launch_bounds__(GJ* GG) k_gdp(const float* q, const float* k, const float* v, const float* a, const float* b,
                                                const float* A_log, const float* dtb, void* S, size_t sstride, float* y, const Meta* m) {
    const int h = blockIdx.x / (GV / GJ), sg = blockIdx.y;
    if (sg >= m->nseg)
        return;

    const int jj = threadIdx.x % GJ, g = threadIdx.x / GJ, j = blockIdx.x % (GV / GJ) * GJ + jj, i0 = g * GI;
    __shared__ float qk[2][QK], red[GN + 1][GG][GJ];
    const size_t sh = sbase(m, sg, sstride, 0) + (size_t)h * GK * GV;
    float s[GI];
#pragma unroll
    for (int ii = 0; ii < GI; ii++)
        s[ii] = sload<ST>(S, sh + (size_t)(i0 + ii) * GV + j);

    // the next token's: 2 of the head's 512 q and k values, the column's v and the beta logits, the decay logit
    float nqk[2], nv[GN], nb[GN], na;
    auto next = [&](int t) {
#pragma unroll
        for (int x = 0; x < 2; x++) {
            const int e = threadIdx.x + x * GJ * GG;
            nqk[x] = e < GK ? q[((size_t)t * GH + h) * GK + e] : k[((size_t)t * GH + h) * GN * GK + e - GK];
        }
#pragma unroll
        for (int x = 0; x < GN; x++) {
            nv[x] = v[(((size_t)t * GH + h) * GN + x) * GV + j];
            nb[x] = b[((size_t)t * GH + h) * GN + x];
        }
        na = a[(size_t)t * GH + h];
    };

    const int ts = m->s0[sg], te = ts + m->sn[sg];
    const float scale = rsqrtf((float)GK), ea = expf(A_log[h]), db = dtb[h];
    next(ts);
    qk[0][threadIdx.x] = nqk[0];
    qk[0][threadIdx.x + GJ * GG] = nqk[1];
    __syncthreads();
    for (int t = ts; t < te; t++) {
        const float* qs = qk[(t - ts) & 1];
        const float xa = na + db, decay = expf(-ea * (xa > 20.f ? xa : log1pf(expf(xa))));
        float vv[GN], beta[GN];
#pragma unroll
        for (int x = 0; x < GN; x++) {
            vv[x] = nv[x];
            beta[x] = sigm(nb[x]);
        }
        if (t + 1 < te)
            next(t + 1);

        // the steps, the decay before the first: e = beta (v - S^T k), S += k e^T, S^T k summed over the groups
#pragma unroll
        for (int x = 0; x < GN; x++) {
            const float* ks = qs + GK + x * GK;
            float mem = 0;
#pragma unroll
            for (int ii = 0; ii < GI; ii++) {
                if (!x)
                    s[ii] *= decay;
                mem += s[ii] * ks[i0 + ii];
            }
            red[x][g][jj] = mem;
            __syncthreads();
            mem = 0;
#pragma unroll
            for (int kk = 0; kk < GG; kk++)
                mem += red[x][kk][jj];
            const float e = (vv[x] - mem) * beta[x];
#pragma unroll
            for (int ii = 0; ii < GI; ii++)
                s[ii] += ks[i0 + ii] * e;
        }

        // the output for q, summed over the groups
        float o = 0;
#pragma unroll
        for (int ii = 0; ii < GI; ii++)
            o += s[ii] * qs[i0 + ii];
        red[GN][g][jj] = o;
        if (t + 1 < te) {
            float* nx = qk[(t - ts + 1) & 1];   // last read by the token before
            nx[threadIdx.x] = nqk[0];
            nx[threadIdx.x + GJ * GG] = nqk[1];
        }
        __syncthreads();
        if (!g) {
            float acc = 0;
#pragma unroll
            for (int kk = 0; kk < GG; kk++)
                acc += red[GN][kk][jj];
            y[((size_t)t * GH + h) * GV + j] = acc * scale;
        }

        if (const int c = ckpt_ahead(m, sg, t)) {
            const size_t sk = sbase(m, sg, sstride, c) + (size_t)h * GK * GV;
#pragma unroll
            for (int ii = 0; ii < GI; ii++)
                sstore<ST>(S, sk + (size_t)(i0 + ii) * GV + j, s[ii]);
        }
    }

#pragma unroll
    for (int ii = 0; ii < GI; ii++)
        sstore<ST>(S, sh + (size_t)(i0 + ii) * GV + j, s[ii]);
}

// Warp-parallel GDP for long segments (T >= 16): 192 blocks x 4 warps (768 warps across 128 SMs), 2 V-columns per warp,
// 4 K-rows per lane in registers, zero shared memory, zero __syncthreads() barriers (warp shuffle reductions only).
template <int ST>
__global__ void __launch_bounds__(128) k_gdp_warp(const float* __restrict__ q, const float* __restrict__ k,
                                                  const float* __restrict__ v, const float* __restrict__ a,
                                                  const float* __restrict__ b, const float* __restrict__ A_log,
                                                  const float* __restrict__ dtb, void* S, size_t sstride,
                                                  float* __restrict__ y, const Meta* m) {
    const int sg = blockIdx.y;
    if (sg >= m->nseg)
        return;

    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 4 + wid;         // 0 .. GH * (GV / 2) - 1
    const int h = gw / (GV / 2), j0 = (gw % (GV / 2)) * 2;
    const int i0 = lane * 4;
    const size_t sh = sbase(m, sg, sstride, 0) + (size_t)h * GK * GV + j0;

    float s0[4], s1[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const size_t idx = sh + (size_t)(i0 + r) * GV;
        s0[r] = sload<ST>(S, idx);
        s1[r] = sload<ST>(S, idx + 1);
    }

    const int ts = m->s0[sg], te = ts + m->sn[sg];
    const float scale = rsqrtf((float)GK), ea = expf(A_log[h]), db = dtb[h];
    for (int t = ts; t < te; t++) {
        const float xa = a[(size_t)t * GH + h] + db;
        const float decay = expf(-ea * (xa > 20.f ? xa : log1pf(expf(xa))));
        const size_t qbase = ((size_t)t * GH + h) * GK;
        const size_t kbase = qbase * GN;
        const size_t vbase = ((size_t)t * GH + h) * GN * GV;
        const size_t bbase = ((size_t)t * GH + h) * GN;

#pragma unroll
        for (int r = 0; r < 4; r++) {
            s0[r] *= decay;
            s1[r] *= decay;
        }

#pragma unroll
        for (int x = 0; x < GN; x++) {
            const float4 kv = ((const float4*)(k + kbase + (size_t)x * GK))[lane];
            const float2 vv = *(const float2*)(v + vbase + (size_t)x * GV + j0);
            const float beta = sigm(b[bbase + x]);
            float m0 = fmaf(s0[0], kv.x, fmaf(s0[1], kv.y, fmaf(s0[2], kv.z, s0[3] * kv.w)));
            float m1 = fmaf(s1[0], kv.x, fmaf(s1[1], kv.y, fmaf(s1[2], kv.z, s1[3] * kv.w)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m0 += __shfl_xor_sync(0xffffffffu, m0, off);
                m1 += __shfl_xor_sync(0xffffffffu, m1, off);
            }
            const float e0 = (vv.x - m0) * beta;
            const float e1 = (vv.y - m1) * beta;
            s0[0] = fmaf(kv.x, e0, s0[0]);
            s0[1] = fmaf(kv.y, e0, s0[1]);
            s0[2] = fmaf(kv.z, e0, s0[2]);
            s0[3] = fmaf(kv.w, e0, s0[3]);
            s1[0] = fmaf(kv.x, e1, s1[0]);
            s1[1] = fmaf(kv.y, e1, s1[1]);
            s1[2] = fmaf(kv.z, e1, s1[2]);
            s1[3] = fmaf(kv.w, e1, s1[3]);
        }

        const float4 qv = ((const float4*)(q + qbase))[lane];
        float o0 = fmaf(s0[0], qv.x, fmaf(s0[1], qv.y, fmaf(s0[2], qv.z, s0[3] * qv.w)));
        float o1 = fmaf(s1[0], qv.x, fmaf(s1[1], qv.y, fmaf(s1[2], qv.z, s1[3] * qv.w)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            o0 += __shfl_xor_sync(0xffffffffu, o0, off);
            o1 += __shfl_xor_sync(0xffffffffu, o1, off);
        }
        if (!lane)
            *(float2*)(y + ((size_t)t * GH + h) * GV + j0) = make_float2(o0 * scale, o1 * scale);

        if (const int c = ckpt_ahead(m, sg, t)) {
            const size_t sk = sbase(m, sg, sstride, c) + (size_t)h * GK * GV + j0;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const size_t idx = sk + (size_t)(i0 + r) * GV;
                sstore<ST>(S, idx, s0[r]);
                sstore<ST>(S, idx + 1, s1[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; r++) {
        const size_t idx = sh + (size_t)(i0 + r) * GV;
        sstore<ST>(S, idx, s0[r]);
        sstore<ST>(S, idx + 1, s1[r]);
    }
}

// Parallel tiled conv4 + silu + L2 norm for single-segment prefills (T >= 64, ckpt < 0):
// Save the 3 pre-tile boundary rows per tile into scratch (<= 6.2 MiB for T=2048), then process all tiles in parallel.
constexpr int PT_PREP = 64;

__global__ void __launch_bounds__(128)
k_gdp_prep_save(const float* q, const float* k, const float* v, float* tail, size_t tstride, float* scratch, const Meta* m) {
    const int b = blockIdx.x, ti = blockIdx.y;
    constexpr int GQ = GH * GK, GKW = GH * GN * GK, GVW = GH * GN * GV, GC = GQ + GKW + GVW;
    const int tid = threadIdx.x;
    const float* x;
    size_t toff;
    int C, c;
    if (b < GH) {
        x = q; toff = 0; C = GQ; c = b * GK + tid;
    } else if (b < GH + GH * GN) {
        x = k; toff = 3 * GQ; C = GKW; c = (b - GH) * GK + tid;
    } else {
        x = v; toff = 3 * (GQ + GKW); C = GVW; c = (b - GH - GH * GN) * 128 + tid;
    }
    const int ts = m->s0[0], sn = m->sn[0];
    const int nt = (sn + PT_PREP - 1) / PT_PREP;
    if (ti >= nt)
        return;
    const int ch = (b < GH) ? c : (b < GH + GH * GN) ? (GQ + c) : (GQ + GKW + c);
    float* tl = tail + toff + sbase(m, 0, tstride, 0);
    float* dst = scratch + (size_t)ti * 3 * GC + ch;
    if (ti == 0) {
        dst[0] = tl[c];
        dst[GC] = tl[C + c];
        dst[2 * GC] = tl[2 * C + c];
    } else {
        const int base = ts + ti * PT_PREP - 3;
        dst[0] = x[(size_t)base * C + c];
        dst[GC] = x[(size_t)(base + 1) * C + c];
        dst[2 * GC] = x[(size_t)(base + 2) * C + c];
    }
    if (ti == nt - 1) {
        const int end = ts + sn;
        tl[c] = x[(size_t)(end - 3) * C + c];
        tl[C + c] = x[(size_t)(end - 2) * C + c];
        tl[2 * C + c] = x[(size_t)(end - 1) * C + c];
    }
}

__global__ void __launch_bounds__(128)
k_gdp_prep_tile(float* q, float* k, float* v, const float* wq, const float* wk, const float* wv, const float* scratch, const Meta* m) {
    const int b = blockIdx.x, ti = blockIdx.y;
    constexpr int GQ = GH * GK, GKW = GH * GN * GK, GVW = GH * GN * GV, GC = GQ + GKW + GVW;
    const int tid = threadIdx.x;
    float* x;
    const float* w;
    int C, c;
    bool do_l2;
    if (b < GH) {
        x = q; w = wq; C = GQ; c = b * GK + tid; do_l2 = true;
    } else if (b < GH + GH * GN) {
        x = k; w = wk; C = GKW; c = (b - GH) * GK + tid; do_l2 = true;
    } else {
        x = v; w = wv; C = GVW; c = (b - GH - GH * GN) * 128 + tid; do_l2 = false;
    }
    const int ts = m->s0[0], sn = m->sn[0];
    const int t0 = ts + ti * PT_PREP, te = min(t0 + PT_PREP, ts + sn);
    if (t0 >= te)
        return;
    const int ch = (b < GH) ? c : (b < GH + GH * GN) ? (GQ + c) : (GQ + GKW + c);
    const float* src = scratch + (size_t)ti * 3 * GC + ch;
    float t0v = src[0], t1v = src[GC], t2v = src[2 * GC];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = t0; t < te; t++) {
        const float in = x[(size_t)t * C + c];
        const float o = w0 * t0v + w1 * t1v + w2 * t2v + w3 * in;
        t0v = t1v;
        t1v = t2v;
        t2v = in;
        float val = o * sigm(o);
        if (do_l2)
            val *= rsqrtf(block_sum(val * val) + 1e-6f);
        x[(size_t)t * C + c] = val;
    }
}

// Chunkwise Tensor-Core WY-representation GDP for single-segment prefills (T >= 64, ckpt < 0):
// Chunk C = 16 tokens -> M = C * GN = 48 micro-steps per chunk. Uses FP16 mma.sync.m16n8k16 with FP32 accumulators,
// FP32 matrix inversion (I + L)^-1, and full FP32 recurrent state S.
// Processes up to WY_PMAX = 512 tokens (32 chunks) per pass using 18.14 MiB of scratch (fits inside idle 24 MiB yd buffer!).
constexpr int WY_C = 16, WY_M = WY_C * GN, WY_PMAX = 512;

__global__ void __launch_bounds__(128)
k_gdp_wy1_tc(const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ a,
             const float* __restrict__ b, const float* __restrict__ A_log, const float* __restrict__ dtb,
             __half* __restrict__ W_buf, float* __restrict__ U_buf, float* __restrict__ G_buf,
             int pass_off, int pass_len, const Meta* m) {
    const int ci = blockIdx.x, h = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = 2 * (lane & 3);
    const int ts = m->s0[0] + pass_off + ci * WY_C;
    const int clen = min(WY_C, pass_len - ci * WY_C);
    if (clen <= 0)
        return;
    const int mlen = clen * GN;

    __shared__ __half sk[WY_M][GK + 8];
    __shared__ float sT[WY_M][WY_M];
    __shared__ __half sTh[WY_M][WY_M + 8];
    __shared__ float sG[WY_M], sB[WY_M];

    // 1. Load K -> __half sk[WY_M][GK] (4 rows per iteration via float4), compute FP32 sG and sB
    const float ea = expf(A_log[h]), db = dtb[h];
    const int krow_t = tid >> 5, kcol4 = (tid & 31) * 4;
    for (int i0 = 0; i0 < WY_M; i0 += 4) {
        const int i = i0 + krow_t;
        if (i < mlen) {
            const int t = ts + i / GN, x = i % GN;
            const float4 kv = *(const float4*)(k + (((size_t)t * GH + h) * GN + x) * GK + kcol4);
            *(uint32_t*)&sk[i][kcol4] = h2(__float2half(kv.x), __float2half(kv.y));
            *(uint32_t*)&sk[i][kcol4 + 2] = h2(__float2half(kv.z), __float2half(kv.w));
        } else {
            *(uint2*)&sk[i][kcol4] = make_uint2(0, 0);
        }
    }
    if (tid < WY_M) {
        if (tid < mlen) {
            const int t = ts + tid / GN, x = tid % GN;
            sB[tid] = sigm(b[((size_t)t * GH + h) * GN + x]);
        } else {
            sB[tid] = 0.f;
        }
    }
    if (tid == 0) {
        float acc = 0.f;
        for (int t = 0; t < clen; t++) {
            const float xa = a[(size_t)(ts + t) * GH + h] + db;
            acc += -ea * (xa > 20.f ? xa : log1pf(expf(xa)));
            sG[t * GN] = acc;
            sG[t * GN + 1] = acc;
            sG[t * GN + 2] = acc;
        }
        for (int i = mlen; i < WY_M; i++)
            sG[i] = acc;
    }
    __syncthreads();
    if (tid < WY_M) {
        G_buf[((size_t)ci * GH + h) * WY_M + tid] = sG[tid];
        sB[tid] = sB[tid];   // keep sB for step 2 & 5
    }

    // 2. Strictly lower-triangular L[i][j] = beta[i] * exp(G[i] - G[j]) * dot(k[i], k[j]) via Tensor Cores (18 tiles of 16x8)
    for (int tile = wid; tile < (WY_M / 16) * (WY_M / 8); tile += 4) {
        const int m0 = (tile / (WY_M / 8)) * 16, n0 = (tile % (WY_M / 8)) * 8;
        if (m0 + 15 <= n0) {
            sT[m0 + r][n0 + c] = 0.f; sT[m0 + r][n0 + c + 1] = 0.f;
            sT[m0 + r + 8][n0 + c] = 0.f; sT[m0 + r + 8][n0 + c + 1] = 0.f;
            continue;
        }
        float v0[4] = {};
#pragma unroll
        for (int k0 = 0; k0 < GK; k0 += 16) {
            const uint32_t av[4] = {
                *(const uint32_t*)&sk[m0 + r][k0 + c],
                *(const uint32_t*)&sk[m0 + r + 8][k0 + c],
                *(const uint32_t*)&sk[m0 + r][k0 + c + 8],
                *(const uint32_t*)&sk[m0 + r + 8][k0 + c + 8]
            };
            const uint32_t bv[2] = {
                *(const uint32_t*)&sk[n0 + r][k0 + c],
                *(const uint32_t*)&sk[n0 + r][k0 + c + 8]
            };
            mma(v0, av, bv);
        }
        auto put = [&](int i, int j, float d) {
            if (i > j && i < mlen)
                sT[i][j] = sB[i] * expf(sG[i] - sG[j]) * d;
            else
                sT[i][j] = (i == j) ? 1.f : 0.f;
        };
        put(m0 + r, n0 + c, v0[0]);
        put(m0 + r, n0 + c + 1, v0[1]);
        put(m0 + r + 8, n0 + c, v0[2]);
        put(m0 + r + 8, n0 + c + 1, v0[3]);
    }
    __syncthreads();

    // 3. Invert (I + L) -> T in-place in FP32 sT[WY_M][WY_M] (barrier before write avoids WAR hazard on sT[i][kk])
    for (int i = 1; i < mlen; i++) {
        float val = 0.f;
        if (tid < i) {
            val = -sT[i][tid];
            for (int kk = tid + 1; kk < i; kk++)
                val = fmaf(-sT[i][kk], sT[kk][tid], val);
        }
        __syncthreads();
        if (tid < i)
            sT[i][tid] = val;
        __syncthreads();
    }
    __shared__ float sSc[WY_M];
    if (tid < WY_M)
        sSc[tid] = (tid < mlen) ? sB[tid] * expf(sG[tid]) : 0.f;
    for (int i = 0; i < WY_M; i++) {
        if (tid < WY_M)
            sTh[i][tid] = __float2half(i < mlen && tid <= i ? sT[i][tid] : 0.f);
    }
    __syncthreads();

    // 4. Scale sk <- beta * exp(G) * K, then W = T @ sk (48x48 @ 48x128) via Tensor Cores -> FP16 W_buf
    for (int i = 0; i < mlen; i++)
        sk[i][tid] = __float2half(__half2float(sk[i][tid]) * sSc[i]);
    __syncthreads();
    __half* Wout = W_buf + ((size_t)ci * GH + h) * WY_M * GK;
    for (int tile = wid; tile < (WY_M / 16) * (GK / 8); tile += 4) {
        const int m0 = (tile / (GK / 8)) * 16, n0 = (tile % (GK / 8)) * 8;
        float v0[4] = {};
#pragma unroll
        for (int k0 = 0; k0 < WY_M; k0 += 16) {
            const uint32_t av[4] = {
                *(const uint32_t*)&sTh[m0 + r][k0 + c],
                *(const uint32_t*)&sTh[m0 + r + 8][k0 + c],
                *(const uint32_t*)&sTh[m0 + r][k0 + c + 8],
                *(const uint32_t*)&sTh[m0 + r + 8][k0 + c + 8]
            };
            const uint32_t bv[2] = {
                h2(sk[k0 + c][n0 + r], sk[k0 + c + 1][n0 + r]),
                h2(sk[k0 + c + 8][n0 + r], sk[k0 + c + 9][n0 + r])
            };
            mma(v0, av, bv);
        }
        *(uint32_t*)&Wout[(size_t)(m0 + r) * GK + n0 + c] = h2(__float2half(v0[0]), __float2half(v0[1]));
        *(uint32_t*)&Wout[(size_t)(m0 + r + 8) * GK + n0 + c] = h2(__float2half(v0[2]), __float2half(v0[3]));
    }
    __syncthreads();

    // 5. Load beta * V -> __half sk[WY_M][GV], then U = T @ sk (48x48 @ 48x64) via Tensor Cores -> FP32 U_buf
    if (tid < GV) {
        for (int i = 0; i < WY_M; i++) {
            if (i < mlen) {
                const int t = ts + i / GN, x = i % GN;
                sk[i][tid] = __float2half(v[(((size_t)t * GH + h) * GN + x) * GV + tid] * sB[i]);
            } else {
                sk[i][tid] = __float2half(0.f);
            }
        }
    }
    __syncthreads();
    float* Uout = U_buf + ((size_t)ci * GH + h) * WY_M * GV;
    for (int tile = wid; tile < (WY_M / 16) * (GV / 8); tile += 4) {
        const int m0 = (tile / (GV / 8)) * 16, n0 = (tile % (GV / 8)) * 8;
        float v0[4] = {};
#pragma unroll
        for (int k0 = 0; k0 < WY_M; k0 += 16) {
            const uint32_t av[4] = {
                *(const uint32_t*)&sTh[m0 + r][k0 + c],
                *(const uint32_t*)&sTh[m0 + r + 8][k0 + c],
                *(const uint32_t*)&sTh[m0 + r][k0 + c + 8],
                *(const uint32_t*)&sTh[m0 + r + 8][k0 + c + 8]
            };
            const uint32_t bv[2] = {
                h2(sk[k0 + c][n0 + r], sk[k0 + c + 1][n0 + r]),
                h2(sk[k0 + c + 8][n0 + r], sk[k0 + c + 9][n0 + r])
            };
            mma(v0, av, bv);
        }
        Uout[(size_t)(m0 + r) * GV + n0 + c] = v0[0];
        Uout[(size_t)(m0 + r) * GV + n0 + c + 1] = v0[1];
        Uout[(size_t)(m0 + r + 8) * GV + n0 + c] = v0[2];
        Uout[(size_t)(m0 + r + 8) * GV + n0 + c + 1] = v0[3];
    }
}

template <int ST>
__global__ void __launch_bounds__(128)
k_gdp_wy2_tc(const float* __restrict__ q, const float* __restrict__ k,
             const __half* __restrict__ W_buf, float* __restrict__ U_buf, const float* __restrict__ G_buf,
             void* S, size_t sstride, float* __restrict__ y, int pass_off, int pass_len, const Meta* m) {
    // 4 blocks per head (16 V-columns each -> 96 blocks = 1 SINGLE WAVE on 128 SMs! Halves W/Q/K global bandwidth!).
    // 4 warps = 128 threads; each warp w owns K-rows [w*32 .. w*32+31] x V-cols [j0 .. j0+15] as 2x2 mma 16x8 tiles S_reg[2][2][4] in full FP32!
    const int h = blockIdx.x >> 2, j0 = (blockIdx.x & 3) * 16;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = 2 * (lane & 3);
    const int kw0 = wid * 32;
    const int ts0 = m->s0[0] + pass_off;
    const int nc = (pass_len + WY_C - 1) / WY_C;
    const float scale = rsqrtf((float)GK);
    const size_t sh = sbase(m, 0, sstride, 0) + (size_t)h * GK * GV + j0;
    const int krow4 = tid >> 5, kcol4 = (tid & 31) * 4;
    const int wrow8 = tid >> 4, wcol8 = (tid & 15) * 8;

    float S_reg[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        const int k0 = kw0 + mt * 16;
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            const int jc = nt * 8 + c;
            S_reg[mt][nt][0] = sload<ST>(S, sh + (size_t)(k0 + r) * GV + jc);
            S_reg[mt][nt][1] = sload<ST>(S, sh + (size_t)(k0 + r) * GV + jc + 1);
            S_reg[mt][nt][2] = sload<ST>(S, sh + (size_t)(k0 + r + 8) * GV + jc);
            S_reg[mt][nt][3] = sload<ST>(S, sh + (size_t)(k0 + r + 8) * GV + jc + 1);
        }
    }

    __shared__ __half sW[WY_M][GK + 8];
    __shared__ __half sS[GK][24];
    __shared__ float sred[4][WY_M][16];
    __shared__ __half sU[WY_M][24];
    __shared__ float sG[WY_M], sExp[WY_M];

    for (int ci = 0; ci < nc; ci++) {
        const int clen = min(WY_C, pass_len - ci * WY_C);
        const int mlen = clen * GN;
        const int ts = ts0 + ci * WY_C;
        const __half* Win = W_buf + ((size_t)ci * GH + h) * WY_M * GK;
        float* Uio = U_buf + ((size_t)ci * GH + h) * WY_M * GV;
        const float* Gin = G_buf + ((size_t)ci * GH + h) * WY_M;

        if (tid < WY_M)
            sG[tid] = Gin[tid];
        // Pack current FP32 S_reg -> __half sS[128][16]
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            const int k0 = kw0 + mt * 16;
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                *(uint32_t*)&sS[k0 + r][nt * 8 + c] = h2(__float2half(S_reg[mt][nt][0]), __float2half(S_reg[mt][nt][1]));
                *(uint32_t*)&sS[k0 + r + 8][nt * 8 + c] = h2(__float2half(S_reg[mt][nt][2]), __float2half(S_reg[mt][nt][3]));
            }
        }
        // Vectorized uint4 load of FP16 W[48][128] (8 rows per iteration -> 6 iterations!)
#pragma unroll
        for (int i0 = 0; i0 < WY_M; i0 += 8)
            *(uint4*)&sW[i0 + wrow8][wcol8] = *(const uint4*)&Win[(size_t)(i0 + wrow8) * GK + wcol8];
        __syncthreads();

        // 1. U_new = U - W @ S: each warp computes W[48][kw0..kw0+31] @ sS[kw0..kw0+31][0..15] (12 mmas!)
#pragma unroll
        for (int m0 = 0; m0 < WY_M; m0 += 16) {
            float acc[2][4] = {};
#pragma unroll
            for (int kt = 0; kt < 2; kt++) {
                const int k0 = kw0 + kt * 16;
                const uint32_t av[4] = {
                    *(const uint32_t*)&sW[m0 + r][k0 + c],
                    *(const uint32_t*)&sW[m0 + r + 8][k0 + c],
                    *(const uint32_t*)&sW[m0 + r][k0 + c + 8],
                    *(const uint32_t*)&sW[m0 + r + 8][k0 + c + 8]
                };
#pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    const uint32_t bv[2] = {
                        h2(sS[k0 + c][nt * 8 + r], sS[k0 + c + 1][nt * 8 + r]),
                        h2(sS[k0 + c + 8][nt * 8 + r], sS[k0 + c + 9][nt * 8 + r])
                    };
                    mma(acc[nt], av, bv);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                sred[wid][m0 + r][nt * 8 + c] = acc[nt][0];
                sred[wid][m0 + r][nt * 8 + c + 1] = acc[nt][1];
                sred[wid][m0 + r + 8][nt * 8 + c] = acc[nt][2];
                sred[wid][m0 + r + 8][nt * 8 + c + 1] = acc[nt][3];
            }
        }
        if (tid < WY_C)
            sExp[tid] = (tid < clen) ? expf(sG[tid * GN + GN - 1]) : 0.f;
        __syncthreads();
        for (int idx = tid; idx < WY_M * 16; idx += 128) {
            const int i = idx >> 4, jj = idx & 15;
            if (i < mlen) {
                const float sum = sred[0][i][jj] + sred[1][i][jj] + sred[2][i][jj] + sred[3][i][jj];
                const float un = Uio[(size_t)i * GV + j0 + jj] - sum;
                Uio[(size_t)i * GV + j0 + jj] = un;
                sU[i][jj] = __float2half(un);
            } else {
                sU[i][jj] = __float2half(0.f);
            }
        }
        // Vectorized float4 load of Q * exp(G_q) -> sW[0..15][0..127] (4 iterations!)
#pragma unroll
        for (int t0 = 0; t0 < WY_C; t0 += 4) {
            const int t = t0 + krow4;
            if (t < clen) {
                const float sc = sExp[t];
                const float4 qv = *(const float4*)(q + ((size_t)(ts + t) * GH + h) * GK + kcol4);
                *(uint32_t*)&sW[t][kcol4] = h2(__float2half(qv.x * sc), __float2half(qv.y * sc));
                *(uint32_t*)&sW[t][kcol4 + 2] = h2(__float2half(qv.z * sc), __float2half(qv.w * sc));
            } else {
                *(uint2*)&sW[t][kcol4] = make_uint2(0, 0);
            }
        }
        __syncthreads();

        // 2. O_inter = scale * (Q * exp(G_q)) @ S -> y (4 mmas per warp!)
        {
            float acc[2][4] = {};
#pragma unroll
            for (int kt = 0; kt < 2; kt++) {
                const int k0 = kw0 + kt * 16;
                const uint32_t av[4] = {
                    *(const uint32_t*)&sW[r][k0 + c],
                    *(const uint32_t*)&sW[r + 8][k0 + c],
                    *(const uint32_t*)&sW[r][k0 + c + 8],
                    *(const uint32_t*)&sW[r + 8][k0 + c + 8]
                };
#pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    const uint32_t bv[2] = {
                        h2(sS[k0 + c][nt * 8 + r], sS[k0 + c + 1][nt * 8 + r]),
                        h2(sS[k0 + c + 8][nt * 8 + r], sS[k0 + c + 9][nt * 8 + r])
                    };
                    mma(acc[nt], av, bv);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                sred[wid][r][nt * 8 + c] = acc[nt][0];
                sred[wid][r][nt * 8 + c + 1] = acc[nt][1];
                sred[wid][r + 8][nt * 8 + c] = acc[nt][2];
                sred[wid][r + 8][nt * 8 + c + 1] = acc[nt][3];
            }
        }
        const float gend = sG[mlen - 1];
        if (tid < WY_M)
            sExp[tid] = (tid < mlen) ? expf(gend - sG[tid]) : 0.f;
        __syncthreads();
        for (int idx = tid; idx < WY_C * 16; idx += 128) {
            const int t = idx >> 4, jj = idx & 15;
            if (t < clen) {
                const float sum = sred[0][t][jj] + sred[1][t][jj] + sred[2][t][jj] + sred[3][t][jj];
                y[((size_t)(ts + t) * GH + h) * GV + j0 + jj] = sum * scale;
            }
        }

        // 3. S_reg = exp(G_end) * S_reg + (K * exp(G_end - G))^T @ U_new (12 mmas per warp, direct FP32 accumulation!)
        const float dend = expf(gend);
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
                for (int x = 0; x < 4; x++)
                    S_reg[mt][nt][x] *= dend;
#pragma unroll
        for (int i0 = 0; i0 < WY_M; i0 += 4) {
            const int i = i0 + krow4;
            if (i < mlen) {
                const int t = ts + i / GN, x = i % GN;
                const float sc = sExp[i];
                const float4 kv = *(const float4*)(k + (((size_t)t * GH + h) * GN + x) * GK + kcol4);
                *(uint32_t*)&sW[i][kcol4] = h2(__float2half(kv.x * sc), __float2half(kv.y * sc));
                *(uint32_t*)&sW[i][kcol4 + 2] = h2(__float2half(kv.z * sc), __float2half(kv.w * sc));
            } else {
                *(uint2*)&sW[i][kcol4] = make_uint2(0, 0);
            }
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            const int m0 = kw0 + mt * 16;
#pragma unroll
            for (int k0 = 0; k0 < WY_M; k0 += 16) {
                const uint32_t av[4] = {
                    h2(sW[k0 + c][m0 + r], sW[k0 + c + 1][m0 + r]),
                    h2(sW[k0 + c][m0 + r + 8], sW[k0 + c + 1][m0 + r + 8]),
                    h2(sW[k0 + c + 8][m0 + r], sW[k0 + c + 9][m0 + r]),
                    h2(sW[k0 + c + 8][m0 + r + 8], sW[k0 + c + 9][m0 + r + 8])
                };
#pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    const uint32_t bv[2] = {
                        h2(sU[k0 + c][nt * 8 + r], sU[k0 + c + 1][nt * 8 + r]),
                        h2(sU[k0 + c + 8][nt * 8 + r], sU[k0 + c + 9][nt * 8 + r])
                    };
                    mma(S_reg[mt][nt], av, bv);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        const int k0 = kw0 + mt * 16;
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            const int jc = nt * 8 + c;
            sstore<ST>(S, sh + (size_t)(k0 + r) * GV + jc, S_reg[mt][nt][0]);
            sstore<ST>(S, sh + (size_t)(k0 + r) * GV + jc + 1, S_reg[mt][nt][1]);
            sstore<ST>(S, sh + (size_t)(k0 + r + 8) * GV + jc, S_reg[mt][nt][2]);
            sstore<ST>(S, sh + (size_t)(k0 + r + 8) * GV + jc + 1, S_reg[mt][nt][3]);
        }
    }
}

__global__ void __launch_bounds__(128)
k_gdp_wy3_tc(const float* __restrict__ q, const float* __restrict__ k,
             const float* __restrict__ U_buf, const float* __restrict__ G_buf,
             float* __restrict__ y, int pass_off, int pass_len, const Meta* m) {
    const int ci = blockIdx.x, h = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = 2 * (lane & 3);
    const int ts = m->s0[0] + pass_off + ci * WY_C;
    const int clen = min(WY_C, pass_len - ci * WY_C);
    if (clen <= 0)
        return;
    const int mlen = clen * GN;
    const float scale = rsqrtf((float)GK);

    __shared__ __half sQ[WY_C][GK + 8];
    __shared__ __half sK[WY_M][GK + 8];
    __shared__ __half sP[WY_C][WY_M + 8];
    __shared__ float sG[WY_M];

    for (int t = 0; t < WY_C; t++)
        sQ[t][tid] = (t < clen) ? __float2half(q[((size_t)(ts + t) * GH + h) * GK + tid]) : __float2half(0.f);
    for (int i = 0; i < WY_M; i++) {
        if (i < mlen) {
            const int t = ts + i / GN, x = i % GN;
            sK[i][tid] = __float2half(k[(((size_t)t * GH + h) * GN + x) * GK + tid]);
        } else {
            sK[i][tid] = __float2half(0.f);
        }
    }
    if (tid < WY_M)
        sG[tid] = G_buf[((size_t)ci * GH + h) * WY_M + tid];
    __syncthreads();

    // 1. P[16][48] = scale * exp(G_q - G_k) * (Q @ K^T) causally masked (6 tiles of 16x8)
    for (int nt = wid; nt < WY_M / 8; nt += 4) {
        const int n0 = nt * 8;
        float v0[4] = {};
#pragma unroll
        for (int k0 = 0; k0 < GK; k0 += 16) {
            const uint32_t av[4] = {
                *(const uint32_t*)&sQ[r][k0 + c],
                *(const uint32_t*)&sQ[r + 8][k0 + c],
                *(const uint32_t*)&sQ[r][k0 + c + 8],
                *(const uint32_t*)&sQ[r + 8][k0 + c + 8]
            };
            const uint32_t bv[2] = {
                *(const uint32_t*)&sK[n0 + r][k0 + c],
                *(const uint32_t*)&sK[n0 + r][k0 + c + 8]
            };
            mma(v0, av, bv);
        }
        auto put = [&](int t, int j, float d) {
            if (t < clen && j <= t * GN + GN - 1)
                sP[t][j] = __float2half(scale * expf(sG[t * GN + GN - 1] - sG[j]) * d);
            else
                sP[t][j] = __float2half(0.f);
        };
        put(r, n0 + c, v0[0]);
        put(r, n0 + c + 1, v0[1]);
        put(r + 8, n0 + c, v0[2]);
        put(r + 8, n0 + c + 1, v0[3]);
    }
    __syncthreads();

    // 2. Load U_new -> __half sK[WY_M][GV] (reuse sK!)
    const float* Uin = U_buf + ((size_t)ci * GH + h) * WY_M * GV;
    if (tid < GV) {
        for (int i = 0; i < WY_M; i++)
            sK[i][tid] = (i < mlen) ? __float2half(Uin[(size_t)i * GV + tid]) : __float2half(0.f);
    }
    __syncthreads();

    // 3. y += P @ U_new (16x48 @ 48x64 -> 8 tiles of 16x8, 2 per warp!)
    for (int nt = wid; nt < GV / 8; nt += 4) {
        const int n0 = nt * 8;
        float v0[4] = {};
#pragma unroll
        for (int k0 = 0; k0 < WY_M; k0 += 16) {
            const uint32_t av[4] = {
                *(const uint32_t*)&sP[r][k0 + c],
                *(const uint32_t*)&sP[r + 8][k0 + c],
                *(const uint32_t*)&sP[r][k0 + c + 8],
                *(const uint32_t*)&sP[r + 8][k0 + c + 8]
            };
            const uint32_t bv[2] = {
                h2(sK[k0 + c][n0 + r], sK[k0 + c + 1][n0 + r]),
                h2(sK[k0 + c + 8][n0 + r], sK[k0 + c + 9][n0 + r])
            };
            mma(v0, av, bv);
        }
        if (r < clen) {
            y[((size_t)(ts + r) * GH + h) * GV + n0 + c] += v0[0];
            y[((size_t)(ts + r) * GH + h) * GV + n0 + c + 1] += v0[1];
        }
        if (r + 8 < clen) {
            y[((size_t)(ts + r + 8) * GH + h) * GV + n0 + c] += v0[2];
            y[((size_t)(ts + r + 8) * GH + h) * GV + n0 + c + 1] += v0[3];
        }
    }
}

// a warp per (token, head)
__global__ void k_gate_norm(const float* o, const float* z, const float* w, float eps, float* y, int n) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= n)
        return;

    const size_t i = (size_t)r * GV + lane;
    const float z0 = z[i], z1 = z[i + 32], x0 = o[i] * z0 * sigm(z0), x1 = o[i + 32] * z1 * sigm(z1);
    const float rs = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / GV + eps);
    const int c = r % GH * GV + lane;
    y[i] = x0 * rs * w[c];
    y[i + 32] = x1 * rs * w[c + 32];
}

__global__ void k_gate_norm_q8(const float* o, const float* z, const float* w, float eps, int8_t* aq, float* as, int n) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= n)
        return;

    const size_t i = (size_t)r * GV + lane;
    const float z0 = z[i], z1 = z[i + 32], x0 = o[i] * z0 * sigm(z0), x1 = o[i + 32] * z1 * sigm(z1);
    const float rs = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / GV + eps);
    const int c = r % GH * GV + lane;
    quant32_warp(x0 * rs * w[c], i, aq, as);
    quant32_warp(x1 * rs * w[c + 32], i + 32, aq, as);
}

// vectorized float4 fp32 GEMV: one block of 256 threads per output row across 1 or 2 matrices sharing X (M <= 8, K % 4 == 0)
template <int MR> __global__ void __launch_bounds__(256)
k_gemvf2_f32(const float* __restrict__ W1, int N1, float* __restrict__ Y1, const float* __restrict__ W2, int N2, float* __restrict__ Y2,
             const float* __restrict__ X, int M, int K) {
    __shared__ float sm[8][MR];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const bool s2 = row >= N1;
    const int n = s2 ? row - N1 : row, N = s2 ? N2 : N1;
    const float4* wr = (const float4*)((s2 ? W2 : W1) + (size_t)n * K);
    float* Y = s2 ? Y2 : Y1;
    const int K4 = K >> 2;
    float acc[MR] = {};
    for (int k = tid; k < K4; k += 256) {
        const float4 w = __ldg(wr + k);
#pragma unroll
        for (int m = 0; m < MR; m++) {
            const float4 x = __ldg((const float4*)(X + (size_t)(m < M ? m : 0) * K) + k);
            acc[m] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    }
#pragma unroll
    for (int m = 0; m < MR; m++) {
        const float v = warp_sum(acc[m]);
        if (!lane)
            sm[wid][m] = v;
    }
    __syncthreads();
    if (!wid && lane < M) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++)
            s += sm[w][lane];
        Y[(size_t)lane * N + n] = s;
    }
}

// ---- sparse MQA

// position p's page (element offset) in segment s's table
__device__ __forceinline__ size_t page_of(const Meta* m, int s, int p) {
    return (size_t)m->page[m->poff[s] + p / KP] * PE;
}

__global__ void k_kv_put(const float* k, const float* v, const float* ik, void* pages, int kvt, const Meta* m) {
    const int t = blockIdx.x, p = m->pos[t];
    const size_t base = page_of(m, m->tseg[t], p), row = base + (size_t)(p % KP) * 2 * AD;
    for (int d = threadIdx.x; d < AD; d += blockDim.x) {
        stk(pages, row + d, kvt, k[(size_t)t * AD + d]);
        stk(pages, row + AD + d, kvt, v[(size_t)t * AD + d]);
    }
    for (int d = threadIdx.x; d < ID; d += blockDim.x)
        stk(pages, base + OI + (size_t)(p % KP) * ID + d, kvt, ik[(size_t)t * ID + d]);
}

// a score from the heads' w relu(q . key), the same bits in either scoring kernel (no fused multiply-adds)
__device__ __forceinline__ float head_sum(float a, float b, float c, float d) {
    return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
}

__device__ __forceinline__ float head_term(float w, float dot) {
    return __fmul_rn(w, fmaxf(dot, 0.f));
}

// the index keys j0 .. j0 + N - 1 of segment s (rows of one page, N a multiple of 16) into ks, 8 values a load
template <int N> __device__ __forceinline__ void load_ikeys(const void* pages, int kvt, const Meta* m, int s, int j0, float (*ks)[ID + 1]) {
    constexpr int U = N * ID / 8 / 256;
    const size_t base = page_of(m, s, j0) + OI + (size_t)(j0 % KP) * ID;
    float x[U][8];
#pragma unroll
    for (int u = 0; u < U; u++) {
        const size_t e = (threadIdx.x + u * 256) * 8;
        if (kvt == KV_F32) {
            const float4 a = *(const float4*)((const float*)pages + base + e), b = *(const float4*)((const float*)pages + base + e + 4);
            x[u][0] = a.x, x[u][1] = a.y, x[u][2] = a.z, x[u][3] = a.w, x[u][4] = b.x, x[u][5] = b.y, x[u][6] = b.z, x[u][7] = b.w;
        } else if (kvt == KV_E4M3) {
            const uint2 r = *(const uint2*)((const uint8_t*)pages + base + e);
#if __CUDA_ARCH__ >= 890
            uint32_t h0, h1, h2, h3;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((uint16_t)(r.x & 0xffffu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((uint16_t)(r.x >> 16)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t)(r.y & 0xffffu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"((uint16_t)(r.y >> 16)));
            const float2 f0 = __half22float2(*(const __half2*)&h0), f1 = __half22float2(*(const __half2*)&h1);
            const float2 f2 = __half22float2(*(const __half2*)&h2), f3 = __half22float2(*(const __half2*)&h3);
            x[u][0] = f0.x, x[u][1] = f0.y, x[u][2] = f1.x, x[u][3] = f1.y;
            x[u][4] = f2.x, x[u][5] = f2.y, x[u][6] = f3.x, x[u][7] = f3.y;
#else
            x[u][0] = e4m3_f(r.x & 0xffu), x[u][1] = e4m3_f(r.x >> 8 & 0xffu), x[u][2] = e4m3_f(r.x >> 16 & 0xffu), x[u][3] = e4m3_f(r.x >> 24);
            x[u][4] = e4m3_f(r.y & 0xffu), x[u][5] = e4m3_f(r.y >> 8 & 0xffu), x[u][6] = e4m3_f(r.y >> 16 & 0xffu), x[u][7] = e4m3_f(r.y >> 24);
#endif
        } else {
            const uint4 r = *(const uint4*)((const uint16_t*)pages + base + e);
            const uint32_t* h = (const uint32_t*)&r;
#pragma unroll
            for (int v = 0; v < 4; v++) {
                x[u][2 * v] = kvt == KV_F16 ? __half2float(__ushort_as_half((uint16_t)h[v])) : __uint_as_float(h[v] << 16);
                x[u][2 * v + 1] = kvt == KV_F16 ? __half2float(__ushort_as_half((uint16_t)(h[v] >> 16))) : __uint_as_float(h[v] & 0xffff0000u);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
        const int e = (threadIdx.x + u * 256) * 8;
#pragma unroll
        for (int v = 0; v < 8; v++)
            ks[e / ID][e % ID + v] = x[u][v];
    }
}

// a block per (IT keys, IQ queries): each thread one (key, query) pair over the 4 heads; a run of queries of one sequence
// shares the keys
constexpr int IT = 32, IQ = 8;

__global__ void __launch_bounds__(256) k_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0,
                                                   int nq, const Meta* m) {
    __shared__ float qs[IQ][IH * ID];
    __shared__ float ks[IT][ID + 1];
    const int j0 = blockIdx.x * IT, q0 = blockIdx.y * IQ, q1 = min(q0 + IQ, nq), k = threadIdx.x % IT, qq = threadIdx.x / IT;
    bool any = false;
    for (int i = q0; i < q1; i++)
        any |= m->pos[t0 + i] >= ITOP && m->pos[t0 + i] >= j0;
    if (!any)
        return;

    for (int i = threadIdx.x; i < (q1 - q0) * IH * ID; i += 256)
        qs[i / (IH * ID)][i % (IH * ID)] = q[(size_t)(t0 + q0) * IH * ID + i];
    for (int a = q0, b; a < q1; a = b) {
        const int s = m->tseg[t0 + a];
        int top = -1;
        for (b = a; b < q1 && m->tseg[t0 + b] == s; b++)
            top = max(top, m->pos[t0 + b]);
        if (top < ITOP || j0 > top)
            continue;

        __syncthreads();
        load_ikeys<IT>(pages, kvt, m, s, j0, ks);   // (rows past top too: unused)
        __syncthreads();
        const int qi = q0 + qq, t = t0 + qi, j = j0 + k;
        if (qi >= a && qi < b && m->pos[t] >= ITOP && j <= m->pos[t]) {
            const float* qr = qs[qq];
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll 8
            for (int d = 0; d < ID; d++) {
                const float x = ks[k][d];
                d0 += qr[d] * x;
                d1 += qr[ID + d] * x;
                d2 += qr[2 * ID + d] * x;
                d3 += qr[3 * ID + d] * x;
            }

            const float* wt = w + (size_t)t * IH;
            sc[(size_t)qi * cap + j] = head_sum(head_term(wt[0], d0), head_term(wt[1], d1), head_term(wt[2], d2), head_term(wt[3], d3));
        }
    }
}

// decode-sized steps: a block per (64 keys, query), a thread per (key, head)
constexpr int IT1 = 64;

__global__ void __launch_bounds__(256) k_idx_score1(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0,
                                                    const Meta* m) {
    __shared__ float qs[IH][ID];
    __shared__ float ks[IT1][ID + 1];
    __shared__ float hs[IH][IT1];
    const int qi = blockIdx.y, t = t0 + qi, p = m->pos[t], s = m->tseg[t];
    if (p < ITOP || (int)blockIdx.x * IT1 > p)
        return;

    for (int i = threadIdx.x; i < IH * ID; i += 256)
        qs[i / ID][i % ID] = q[(size_t)t * IH * ID + i];
    const int k = threadIdx.x % IT1, h = threadIdx.x / IT1;
    const float wt = w[(size_t)t * IH + h];
    for (int j0 = blockIdx.x * IT1; j0 <= p; j0 += gridDim.x * IT1) {
        load_ikeys<IT1>(pages, kvt, m, s, j0, ks);   // (rows past p too: unused)
        __syncthreads();
        float dot = 0;
#pragma unroll 8
        for (int d = 0; d < ID; d++)
            dot += qs[h][d] * ks[k][d];
        hs[h][k] = head_term(wt, dot);
        __syncthreads();
        if (threadIdx.x < IT1 && j0 + threadIdx.x <= p)
            sc[(size_t)qi * cap + j0 + threadIdx.x] = head_sum(hs[0][threadIdx.x], hs[1][threadIdx.x], hs[2][threadIdx.x], hs[3][threadIdx.x]);
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t okey(float f) {   // order-preserving
    const uint32_t u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

// over the threads' bins (hist, n bins, bins b..b+per-1 a thread): the bin b with at least need values at or above it and
// fewer above; *above: the values above it
__device__ int find_bin(const uint32_t* hist, int n, int need, int* above) {
    __shared__ int res[2];
    const int per = (n + blockDim.x - 1) / blockDim.x, b0 = n - (threadIdx.x + 1) * per;   // thread 0: the top bins
    int c = 0;
    for (int b = b0; b < b0 + per; b++)
        if (b >= 0)
            c += hist[b];
    int tot;
    const int before = block_scan(c, &tot);   // the values in higher bins than this thread's
    if (before < need && before + c >= need) {
        int a = before;
        for (int b = b0 + per - 1; b >= b0; b--) {
            if (b < 0)
                continue;
            if (a + (int)hist[b] >= need) {
                res[0] = b;
                res[1] = a;
                break;
            }
            a += hist[b];
        }
    }

    __syncthreads();
    *above = res[1];
    const int r = res[0];
    __syncthreads();
    return r;
}

constexpr int TU = 8;   // values a thread loads at a time in the passes of the top-k

// the K-th largest key of key(i), i < n (n > K): its value and how many of that value to keep (the rest are above)
template <class F> __device__ void kth_key(F key, int n, int K, uint32_t* thr, int* ntie) {
    __shared__ uint32_t hist[4096];
    int need = K, above;
    uint32_t prefix = 0;
    const int shifts[3] = { 20, 8, 0 }, bits[3] = { 12, 12, 8 };
    for (int lv = 0; lv < 3; lv++) {
        const int nb = 1 << bits[lv];
        for (int i = threadIdx.x; i < nb; i += blockDim.x)
            hist[i] = 0;
        __syncthreads();
        for (int i0 = threadIdx.x; i0 < n; i0 += TU * blockDim.x) {
            uint32_t k[TU];
#pragma unroll
            for (int u = 0; u < TU; u++)
                k[u] = i0 + u * blockDim.x < n ? key(i0 + u * blockDim.x) : 0;
#pragma unroll
            for (int u = 0; u < TU; u++)
                if (i0 + u * blockDim.x < n && (lv == 0 || (k[u] >> (shifts[lv] + bits[lv])) == prefix))
                    atomicAdd(&hist[(k[u] >> shifts[lv]) & (nb - 1)], 1u);
        }

        __syncthreads();
        const int b = find_bin(hist, nb, need, &above);
        need -= above;
        prefix = prefix << bits[lv] | (uint32_t)b;
    }

    *thr = prefix;
    *ntie = need;
}

// keep(i) for i < n: the values above thr and the first ntie equal to it; emit(i, rank) in order of i. Each warp takes a
// stretch of whole rounds of 32 values: a pass counts its values above thr and equal to it, a second ranks them from its
// ballots and the counts of the stretches before
template <class F, class E> __device__ void collect(F key, int n, uint32_t thr, int ntie, E emit) {
    __shared__ int cg[32], ce[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int per = (n + nw * 32 - 1) / (nw * 32) * 32, s0 = w * per, s1 = min(n, s0 + per);
    const unsigned lt = (1u << lane) - 1;
    int ng = 0, ne = 0;
    for (int i0 = s0 + lane; i0 - lane < s1; i0 += TU * 32) {
        uint32_t k[TU];
#pragma unroll
        for (int u = 0; u < TU; u++)
            k[u] = i0 + u * 32 < s1 ? key(i0 + u * 32) : 0;
#pragma unroll
        for (int u = 0; u < TU; u++) {
            ng += i0 + u * 32 < s1 && k[u] > thr;
            ne += i0 + u * 32 < s1 && k[u] == thr;
        }
    }
    for (int o = 16; o; o >>= 1) {
        ng += __shfl_xor_sync(0xffffffffu, ng, o);
        ne += __shfl_xor_sync(0xffffffffu, ne, o);
    }
    if (!lane) {
        cg[w] = ng;
        ce[w] = ne;
    }

    __syncthreads();
    ng = ne = 0;
    for (int x = 0; x < w; x++) {
        ng += cg[x];
        ne += ce[x];
    }
    for (int i0 = s0 + lane; i0 - lane < s1; i0 += TU * 32) {
        uint32_t k[TU];
#pragma unroll
        for (int u = 0; u < TU; u++)
            k[u] = i0 + u * 32 < s1 ? key(i0 + u * 32) : 0;
#pragma unroll
        for (int u = 0; u < TU; u++) {
            const int i = i0 + u * 32;
            const bool gt = i < s1 && k[u] > thr, eq = i < s1 && k[u] == thr;
            const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
            const int rg = ng + __popc(bg & lt), re = ne + __popc(be & lt);
            if (gt)
                emit(i, rg + min(re, ntie));
            else if (eq && re < ntie)
                emit(i, rg + re);
            ng += __popc(bg);
            ne += __popc(be);
        }
    }
}

__global__ void __launch_bounds__(1024) k_idx_top(const float* sc, int cap, int* sel, int t0, const Meta* m) {
    const int qi = blockIdx.x, t = t0 + qi, p = m->pos[t];
    if (p < ITOP)
        return;

    int* o = sel + (size_t)t * ITOP;
    const float* x = sc + (size_t)qi * cap;
    auto key = [x](int i) { return okey(x[i]); };
    uint32_t thr;
    int ntie;
    kth_key(key, p + 1, ITOP, &thr, &ntie);
    collect(key, p + 1, thr, ntie, [o](int i, int r) { o[r] = i; });
}

// Attention as flash attention on the tensor cores (as rt/glm.cu's): a block per (token, split of the keys), 32 keys a
// tile; a warp owns 32 of the 256 dims in q.K and in P V (K, V f16 in shared memory, rows padded against bank conflicts),
// two heads in the softmax between (a key a lane). Its keys: the positions 0 .. p (p < 2048), else the selected ones,
// their pages' rows looked up first
// Compact AttnMem: M.v is disjoint in time from (M.k, M.s), shrinking SMEM from 59.4 KB to 42.6 KB (2x SM occupancy on Ada)
constexpr int AT = 32, AW = 32, AR = AD + 8;   // keys a tile, dims a warp, a K or V row in shared memory
struct AttnMem {
    union {
        struct {
            __half k[AT][AR];
            float s[AD / AW][AH][AT];   // the warps' parts of the scores
        };
        __half v[AT][AR];
    };
    __half p[AH][AT];
    float f[AH];                // what the tile's new maximum leaves of the sums so far
    uint32_t row[ITOP];         // the block's keys: page * KP + row
};

// 8 elements of a page (offset a multiple of 8): f16, bf16 and e4m3 as they are, f32 as f16
__device__ __forceinline__ uint4 load8(const void* pages, size_t off, int kvt) {
    if (kvt == KV_E4M3) {
        const uint2 r = *(const uint2*)((const uint8_t*)pages + off);
        return make_uint4(r.x, r.y, 0, 0);
    }
    if (kvt != KV_F32)
        return *(const uint4*)((const uint16_t*)pages + off);
    const float4 a = *(const float4*)((const float*)pages + off), b = *(const float4*)((const float*)pages + off + 4);
    return make_uint4(h2(__float2half(a.x), __float2half(a.y)), h2(__float2half(a.z), __float2half(a.w)), h2(__float2half(b.x), __float2half(b.y)),
                      h2(__float2half(b.z), __float2half(b.w)));
}

// load8's 8 elements as f16
__device__ __forceinline__ uint4 to_f16(uint4 u, int kvt) {
    if (kvt == KV_E4M3) {
#if __CUDA_ARCH__ >= 890
        uint32_t h0, h1, h2v, h3;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((uint16_t)(u.x & 0xffffu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((uint16_t)(u.x >> 16)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2v) : "h"((uint16_t)(u.y & 0xffffu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"((uint16_t)(u.y >> 16)));
        return make_uint4(h0, h1, h2v, h3);
#else
        return make_uint4(h2(__float2half(e4m3_f(u.x & 0xffu)), __float2half(e4m3_f(u.x >> 8 & 0xffu))),
                          h2(__float2half(e4m3_f(u.x >> 16 & 0xffu)), __float2half(e4m3_f(u.x >> 24))),
                          h2(__float2half(e4m3_f(u.y & 0xffu)), __float2half(e4m3_f(u.y >> 8 & 0xffu))),
                          h2(__float2half(e4m3_f(u.y >> 16 & 0xffu)), __float2half(e4m3_f(u.y >> 24))));
#endif
    }
    if (kvt != KV_BF16)
        return u;
    uint32_t* x = (uint32_t*)&u;
#pragma unroll
    for (int e = 0; e < 4; e++)
        x[e] = h2(__float2half(__uint_as_float(x[e] << 16)), __float2half(__uint_as_float(x[e] & 0xffff0000u)));
    return u;
}

__global__ void __launch_bounds__(256) k_attn(const float* q, const void* pages, const int* sel, int kvt, float* out, float* part, const Meta* m) {
    extern __shared__ __align__(16) char smem[];
    AttnMem& M = *(AttnMem*)smem;
    const int t = blockIdx.y, ns = gridDim.z, i = threadIdx.x, w = i >> 5, lane = i & 31;
    const int r = lane >> 2, c = 2 * (lane & 3), d0 = w * AW;   // a fragment's row (and row + 8), its pair of columns
    const int p = m->pos[t], s = m->tseg[t];
    const bool dense = p < ITOP;
    const int nk = dense ? p + 1 : ITOP;
    const int k0 = (int)((int64_t)nk * blockIdx.z / ns), k1 = (int)((int64_t)nk * (blockIdx.z + 1) / ns);
    const int* st = sel + (size_t)t * ITOP;

    uint32_t qa[AW / 16][4];
    const float* qh = q + (size_t)t * AH * AD + d0 + c;
    auto q2 = [qh](int h, int d) {
        const __half2 v = __floats2half2_rn(qh[h * AD + d] * (1.f / 16), qh[h * AD + d + 1] * (1.f / 16));   // 1 / sqrt(256)
        return *(const uint32_t*)&v;
    };
#pragma unroll
    for (int k = 0; k < AW / 16; k++) {
        qa[k][0] = q2(r, k * 16);
        qa[k][1] = q2(r + 8, k * 16);
        qa[k][2] = q2(r, k * 16 + 8);
        qa[k][3] = q2(r + 8, k * 16 + 8);
    }

    float acc[AW / 8][4] = {}, mx[AH / 8], l[AH / 8] = {};
#pragma unroll
    for (int j = 0; j < AH / 8; j++)
        mx[j] = -1e30f;

    for (int x = k0 + i; x < k1; x += blockDim.x) {
        const int pk = dense ? x : st[x];
        M.row[x - k0] = (uint32_t)m->page[m->poff[s] + pk / KP] * KP + pk % KP;
    }

    // a tile in registers: 8 elements of 4 keys' K (or V) rows a thread; V loads overlap q.K+softmax, next K overlaps P V
    constexpr int NU = AT * (AD / 8) / 256, KS = 256 / (AD / 8);
    const int lk = i / (AD / 8), ld = i % (AD / 8) * 8;   // the thread's first key, its elements in [0, AD)
    uint4 pre_k[NU], pre_v[NU];
    auto fetch_half = [&](int kb, int v_off, uint4* dst) {
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const int x = kb + lk + u * KS;
            dst[u] = make_uint4(0, 0, 0, 0);
            if (x < k1) {
                const uint32_t rw = M.row[x - k0];
                dst[u] = load8(pages, (size_t)(rw / KP) * PE + (size_t)(rw % KP) * 2 * AD + v_off + ld, kvt);
            }
        }
    };

    __syncthreads();
    if (k0 < k1)
        fetch_half(k0, 0, pre_k);
    for (int kb = k0; kb < k1; kb += AT) {
        const int nt = min(AT, k1 - kb);
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NU; u++)
            *(uint4*)&M.k[lk + u * KS][ld] = to_f16(pre_k[u], kvt);
        fetch_half(kb, AD, pre_v);
        __syncthreads();
#pragma unroll
        for (int kg = 0; kg < AT / 8; kg++) {   // q.K
            float v[4] = {};
            const __half* kr = &M.k[kg * 8 + r][d0 + c];
#pragma unroll
            for (int k = 0; k < AW / 16; k++) {
                const uint32_t kv[2] = { *(const uint32_t*)(kr + k * 16), *(const uint32_t*)(kr + k * 16 + 8) };
                mma(v, qa[k], kv);
            }

            float *a = &M.s[w][r][kg * 8 + c], *b = &M.s[w][r + 8][kg * 8 + c];
            a[0] = v[0], a[1] = v[1], b[0] = v[2], b[1] = v[3];
        }

        __syncthreads();
#pragma unroll
        for (int j = 0; j < AH / 8; j++) {   // the softmax under a running maximum
            const int h = w * (AH / 8) + j;
            float v = 0;
#pragma unroll
            for (int x = 0; x < AD / AW; x++)
                v += M.s[x][h][lane];
            float tm = lane < nt ? v : -1e30f;
            for (int o = 16; o; o >>= 1)
                tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            tm = fmaxf(tm, mx[j]);
            const float f = expf(mx[j] - tm);
            const __half e = __float2half(lane < nt ? expf(v - tm) : 0.f);
            M.p[h][lane] = e;
            l[j] = l[j] * f + warp_sum(__half2float(e));
            mx[j] = tm;
            if (!lane)
                M.f[h] = f;
        }

        __syncthreads();
#pragma unroll
        for (int u = 0; u < NU; u++)
            *(uint4*)&M.v[lk + u * KS][ld] = to_f16(pre_v[u], kvt);
        if (kb + AT < k1)
            fetch_half(kb + AT, 0, pre_k);
        __syncthreads();
        uint32_t pa[AT / 16][4];
        const float f0 = M.f[r], f1 = M.f[r + 8];
#pragma unroll
        for (int n = 0; n < AW / 8; n++)
            acc[n][0] *= f0, acc[n][1] *= f0, acc[n][2] *= f1, acc[n][3] *= f1;
#pragma unroll
        for (int k = 0; k < AT / 16; k++) {
            pa[k][0] = *(const uint32_t*)&M.p[r][k * 16 + c];
            pa[k][1] = *(const uint32_t*)&M.p[r + 8][k * 16 + c];
            pa[k][2] = *(const uint32_t*)&M.p[r][k * 16 + 8 + c];
            pa[k][3] = *(const uint32_t*)&M.p[r + 8][k * 16 + 8 + c];
        }
#pragma unroll
        for (int k = 0; k < AT / 16; k++)   // P V
#pragma unroll
            for (int n = 0; n < AW / 8; n++) {
                const int d = d0 + n * 8 + r, x = k * 16 + c;
                const uint32_t kv[2] = { h2(M.v[x][d], M.v[x + 1][d]), h2(M.v[x + 8][d], M.v[x + 9][d]) };
                mma(acc[n], pa[k], kv);
            }
    }

    // rows of 256 sums over their weights' sum, or (split keys) the partial sums, their maximum and weight for k_attn_join
    static_assert(AH / 8 == 2, "two heads a warp");
    __syncthreads();
    if (ns == 1) {
        if (lane < 2)
            M.f[w * 2 + lane] = 1 / (lane ? l[1] : l[0]);
        __syncthreads();
    } else if (lane < 2) {
        float* pp = part + (((size_t)t * AH + w * 2 + lane) * ns + blockIdx.z) * (AD + 2);
        pp[AD] = lane ? mx[1] : mx[0];
        pp[AD + 1] = lane ? l[1] : l[0];
    }

#pragma unroll
    for (int x = 0; x < 2; x++) {
        const int h = r + 8 * x;
        const float f = ns == 1 ? M.f[h] : 1.f;
        float* o = ns == 1 ? out + ((size_t)t * AH + h) * AD : part + (((size_t)t * AH + h) * ns + blockIdx.z) * (AD + 2);
#pragma unroll
        for (int n = 0; n < AW / 8; n++) {
            o[d0 + n * 8 + c] = acc[n][2 * x] * f;
            o[d0 + n * 8 + c + 1] = acc[n][2 * x + 1] * f;
        }
    }
}

constexpr int NSPLIT = 32;   // key splits at most

// a block per (token, head), a thread per dim
__global__ void __launch_bounds__(AD) k_attn_join(const float* part, float* out, int ns) {
    __shared__ float mz[NSPLIT], lz[NSPLIT];
    const int th = blockIdx.x, d = threadIdx.x;   // token * AH + head, dim
    const float* pp = part + (size_t)th * ns * (AD + 2);
    if (d < ns) {
        mz[d] = pp[d * (AD + 2) + AD];
        lz[d] = pp[d * (AD + 2) + AD + 1];
    }

    __syncthreads();
    float M = -1e30f, L = 0, a = 0;
    for (int z = 0; z < ns; z++)
        M = fmaxf(M, mz[z]);
#pragma unroll 8
    for (int z = 0; z < ns; z++) {
        const float f = expf(mz[z] - M);
        L += lz[z] * f;
        a += pp[z * (AD + 2) + d] * f;
    }
    out[(size_t)th * AD + d] = a / L;
}

__global__ void k_layernorm(const float* x, const float* w, const float* b, float* y, int n, float eps) {
    const float* r = x + (size_t)blockIdx.x * n;
    float s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        s += r[i];
    const float mean = block_sum(s) / n;
    float v = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        v += (r[i] - mean) * (r[i] - mean);
    const float rs = rsqrtf(block_sum(v) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[(size_t)blockIdx.x * n + i] = (r[i] - mean) * rs * w[i] + b[i];
}

__global__ void k_layernorm_q8(const float* x, const float* w, const float* b, int8_t* aq, float* as, int n, float eps) {
    const float* r = x + (size_t)blockIdx.x * n;
    float s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        s += r[i];
    const float mean = block_sum(s) / n;
    float v = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        v += (r[i] - mean) * (r[i] - mean);
    const float rs = rsqrtf(block_sum(v) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        quant32_warp((r[i] - mean) * rs * w[i] + b[i], (size_t)blockIdx.x * n + i, aq, as);
}

// ---- FFN

// a warp per token, 16 experts a lane
__global__ void k_topk(const float* lg, const float* b, float scale, int T, int* ids, float* wts) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T)
        return;

    float s[NE / 32], v[NE / 32];
#pragma unroll
    for (int j = 0; j < NE / 32; j++) {
        const int e = j * 32 + lane;
        s[j] = sigm(lg[(size_t)t * NE + e]);
        v[j] = rankable(s[j] + b[e]);
    }

    float top[MK];
    int ix[MK];
    for (int k = 0; k < MK; k++) {
        float bv = -INFINITY, bs = 0;
        int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < NE / 32; j++)
            if (v[j] > bv) {
                bv = v[j];
                bs = s[j];
                bi = j * 32 + lane;
            }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o), os = __shfl_xor_sync(0xffffffffu, bs, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bs = os;
                bi = oi;
            }
        }

        top[k] = bs;
        ix[k] = bi;
#pragma unroll
        for (int j = 0; j < NE / 32; j++)
            if (bi == j * 32 + lane)
                v[j] = -INFINITY;
    }

    if (!lane) {
        float sum = 0;
        for (int k = 0; k < MK; k++)
            sum += top[k];
        sum = fmaxf(sum, FLT_MIN);
        for (int k = 0; k < MK; k++) {
            ids[t * MK + k] = ix[k];
            wts[t * MK + k] = top[k] / sum * scale;
        }
    }
}

// as rt/ops.cu's moe_plan: one block of NE threads, groups of resident experts (ascending id), their rows, pos per
// assignment. Each group's rows in token order (k_gemv_g's passes of 8 make a row's bits depend on its place in the
// group, so it is the same place in every run): one warp places 32 assignments at a time, each at its expert's next
// row plus its rank among the warp's assignments of that expert
__global__ void __launch_bounds__(NE) k_moe_plan_large(const int* ids, const int* slot, int n, int slot_lo, int slot_hi, int* ng, int* gslot,
                                                       int* off, int* rows, int* pos, int* nmiss) {
    __shared__ int cnt[NE], sc[NE], base[NE], s_slot[NE], miss;
    const int e = threadIdx.x;
    cnt[e] = 0;
    const int sl = slot[e];
    s_slot[e] = (sl >= slot_lo && sl < slot_hi) ? sl : -1;
    if (!e)
        miss = 0;
    __syncthreads();
    for (int i = e; i < n; i += NE) {
        const int x = ids[i];
        const bool res = s_slot[x] >= 0;
        atomicAdd(res ? &cnt[x] : &miss, 1);
    }
    __syncthreads();
    if (!e)
        *nmiss = miss;
    sc[e] = cnt[e] * 1024 + (cnt[e] > 0);
    __syncthreads();
    for (int o = 1; o < NE; o <<= 1) {
        const int v = e >= o ? sc[e - o] : 0;
        __syncthreads();
        sc[e] += v;
        __syncthreads();
    }
    const int x = sc[e] - cnt[e] * 1024 - (cnt[e] > 0), g = x & 1023, o = x >> 10;
    base[e] = o;
    if (cnt[e]) {
        gslot[g] = s_slot[e];
        off[g] = o;
    }
    if (e == NE - 1) {
        *ng = sc[e] & 1023;
        off[sc[e] & 1023] = sc[e] >> 10;
    }
    __syncthreads();
    for (int i = e; i < n; i += NE) {
        const int ex = ids[i];
        if (s_slot[ex] >= 0) {
            const int p = atomicAdd(&base[ex], 1);
            pos[i] = p;
            rows[p] = i / MK;
        } else {
            pos[i] = -1;
        }
    }
}

__global__ void __launch_bounds__(NE) k_moe_plan(const int* ids, const int* slot, int n, int* ng, int* gslot, int* off, int* rows, int* pos,
                                                 int* nmiss) {
    __shared__ int cnt[NE], sc[NE], base[NE], miss;
    __shared__ short ex[MTX * MK];   // the assignment's expert if resident, else -1
    const int e = threadIdx.x;
    cnt[e] = 0;
    if (!e)
        miss = 0;
    __syncthreads();
    for (int i = e; i < n; i += NE) {
        const int x = ids[i];
        const bool res = slot[x] >= 0;
        ex[i] = res ? x : -1;
        atomicAdd(res ? &cnt[x] : &miss, 1);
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

    const int x = sc[e] - cnt[e] * 1024 - (cnt[e] > 0), g = x & 1023, o = x >> 10;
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
    if (e >= 32)
        return;

    for (int c = 0; c < n; c += 32) {
        const int i = c + e, x = i < n ? ex[i] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, x < 0 ? NE + e : x);
        const int p = x < 0 ? -1 : base[x] + __popc(peers & ((1u << e) - 1));
        __syncwarp();
        if (x >= 0 && (peers >> e) == 1)   // the expert's last lane
            base[x] += __popc(peers);
        __syncwarp();
        if (i < n) {
            pos[i] = p;
            if (p >= 0)
                rows[p] = i / MK;
        }
    }
}

// fused top-k + moe_plan for decode steps (T <= 16): 1 block of NE=512 threads, warp-scan prefix sum (4 barriers total)
__global__ void __launch_bounds__(NE) k_route_fused(const float* lg, const float* b, float scale, int T, int* ids, float* wts,
                                                    const int* slot, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss) {
    __shared__ int cnt[NE], base[NE], wsum[16], woff[16], miss;
    __shared__ short ex[16 * MK];
    const int e = threadIdx.x, wid = e >> 5, lane = e & 31;
    cnt[e] = 0;
    if (!e)
        miss = 0;
    __syncthreads();

    if (wid < T) {
        const int t = wid;
        float s[NE / 32], v[NE / 32];
#pragma unroll
        for (int j = 0; j < NE / 32; j++) {
            const int ee = j * 32 + lane;
            s[j] = sigm(lg[(size_t)t * NE + ee]);
            v[j] = rankable(s[j] + b[ee]);
        }

        float top[MK];
        int ix[MK];
        for (int k = 0; k < MK; k++) {
            float bv = -INFINITY, bs = 0;
            int bi = 1 << 30;
#pragma unroll
            for (int j = 0; j < NE / 32; j++)
                if (v[j] > bv) {
                    bv = v[j];
                    bs = s[j];
                    bi = j * 32 + lane;
                }
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o), os = __shfl_xor_sync(0xffffffffu, bs, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bs = os;
                    bi = oi;
                }
            }

            top[k] = bs;
            ix[k] = bi;
#pragma unroll
            for (int j = 0; j < NE / 32; j++)
                if (bi == j * 32 + lane)
                    v[j] = -INFINITY;
        }

        if (!lane) {
            float sum = 0;
            for (int k = 0; k < MK; k++)
                sum += top[k];
            sum = fmaxf(sum, FLT_MIN);
            for (int k = 0; k < MK; k++) {
                const int x = ix[k];
                ids[t * MK + k] = x;
                wts[t * MK + k] = top[k] / sum * scale;
                const bool res = slot[x] >= 0;
                ex[t * MK + k] = res ? (short)x : -1;
                atomicAdd(res ? &cnt[x] : &miss, 1);
            }
        }
    }

    __syncthreads();
    if (!e)
        *nmiss = miss;
    const int val = cnt[e] * 1024 + (cnt[e] > 0);
    int sc = val;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, sc, o);
        if (lane >= o)
            sc += y;
    }
    if (lane == 31)
        wsum[wid] = sc;
    __syncthreads();
    if (!wid) {
        const int orig = lane < 16 ? wsum[lane] : 0;
        int ws = orig;
        for (int o = 1; o < 16; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ws, o);
            if (lane >= o)
                ws += y;
        }
        if (lane < 16)
            woff[lane] = ws - orig;
    }
    __syncthreads();
    sc += woff[wid];

    const int x = sc - val, g = x & 1023, o = x >> 10;
    base[e] = o;
    if (cnt[e]) {
        gslot[g] = slot[e];
        off[g] = o;
    }
    if (e == NE - 1) {
        *ng = sc & 1023;
        off[sc & 1023] = sc >> 10;
    }

    __syncthreads();
    if (e >= 32)
        return;

    const int n = T * MK;
    for (int c = 0; c < n; c += 32) {
        const int i = c + e, xv = i < n ? ex[i] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, xv < 0 ? NE + e : xv);
        const int p = xv < 0 ? -1 : base[xv] + __popc(peers & ((1u << e) - 1));
        __syncwarp();
        if (xv >= 0 && (peers >> e) == 1)
            base[xv] += __popc(peers);
        __syncwarp();
        if (i < n) {
            pos[i] = p;
            if (p >= 0)
                rows[p] = i / MK;
        }
    }
}

__global__ void k_relu2(const float* x, float* h, size_t n, float c) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        const float r = fmaxf(c * tanhf(x[i] / c), 0.f);
        h[i] = r * r;
    }
}

__global__ void __launch_bounds__(256) k_relu2_q8(const float* __restrict__ x, int8_t* aq, float* as, size_t n, float c) {
    const size_t i = blockIdx.x * (size_t)256 + threadIdx.x;
    if (i < n) {
        const float r = fmaxf(c * tanhf(x[i] / c), 0.f);
        quant32_warp(r * r, i, aq, as);
    }
}

__global__ void __launch_bounds__(256)
k_relu2_moe_q8(const float* __restrict__ x, int8_t* aq, float* as, const int* ng, const int* goff, int row_w, float c) {
    const size_t n = (size_t)goff[*ng] * row_w;
    const size_t i = blockIdx.x * (size_t)256 + threadIdx.x;
    if (i >= n)
        return;
    const float r = fmaxf(c * tanhf(x[i] / c), 0.f);
    quant32_warp(r * r, i, aq, as);
}

// One block of DL/4 = 192 threads per token (float4 vectorized); when accum==1 and a token has 0 active experts in this
// batch, returns immediately without touching yg (eliminates gigabytes of wasted VRAM traffic during MoE streaming).
__global__ void __launch_bounds__(DL / 4) k_moe_gather(const float* __restrict__ yd, const int* __restrict__ pos, const float* __restrict__ wts,
                                                       float* __restrict__ yg, int T, int accum) {
    const int t = blockIdx.x, tid = threadIdx.x;
    if (t >= T)
        return;

    __shared__ int sp[MK];
    __shared__ float sw[MK];
    __shared__ int scnt;
    if (tid == 0) {
        int c = 0;
        const int* pt = pos + (size_t)t * MK;
        const float* wt = wts + (size_t)t * MK;
#pragma unroll
        for (int k = 0; k < MK; k++) {
            const int p = pt[k];
            if (p >= 0) {
                sp[c] = p;
                sw[c] = wt[k];
                c++;
            }
        }
        scnt = c;
    }
    __syncthreads();
    const int cnt = scnt;
    if (!cnt) {
        if (!accum)
            ((float4*)(yg + (size_t)t * DL))[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    float4* ygp = (float4*)(yg + (size_t)t * DL);
    float4 s = accum ? ygp[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < cnt; k++) {
        const float4 yv = ((const float4*)(yd + (size_t)sp[k] * DL))[tid];
        const float w = sw[k];
        s.x = fmaf(w, yv.x, s.x);
        s.y = fmaf(w, yv.y, s.y);
        s.z = fmaf(w, yv.z, s.z);
        s.w = fmaf(w, yv.w, s.w);
    }
    ygp[tid] = s;
}

__global__ void k_latent_norm(const float* yg, const float* yr, const int* nmiss, const float* w, float eps, float* out) {
    const int t = blockIdx.x;
    const bool miss = *nmiss;
    float y[DL / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < DL / 256; k++) {
        const size_t i = (size_t)t * DL + threadIdx.x + k * 256;
        y[k] = (yg ? yg[i] : 0.f) + (miss ? yr[i] : 0.f);
        ss += y[k] * y[k];
    }

    const float rs = rsqrtf(block_sum(ss) / DL + eps);
#pragma unroll
    for (int k = 0; k < DL / 256; k++) {
        const int i = threadIdx.x + k * 256;
        out[(size_t)t * DL + i] = y[k] * rs * w[i];
    }
}

__global__ void k_latent_norm_q8(const float* yg, const float* yr, const int* nmiss, const float* w, float eps, int8_t* aq, float* as) {
    const int t = blockIdx.x;
    const bool miss = *nmiss;
    float y[DL / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < DL / 256; k++) {
        const size_t i = (size_t)t * DL + threadIdx.x + k * 256;
        y[k] = (yg ? yg[i] : 0.f) + (miss ? yr[i] : 0.f);
        ss += y[k] * y[k];
    }

    const float rs = rsqrtf(block_sum(ss) / DL + eps);
#pragma unroll
    for (int k = 0; k < DL / 256; k++) {
        const int i = threadIdx.x + k * 256;
        quant32_warp(y[k] * rs * w[i], (size_t)t * DL + i, aq, as);
    }
}

// ---- MTP

// a block a row: Q8_0 blocks of 32 (an f16 scale, 32 int8), 34 bytes each
__global__ void k_embed_q8(const uint8_t* tab, const int* ids, float* out) {
    const uint8_t* r = tab + (size_t)ids[blockIdx.x] * (D / 32 * 34);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const uint8_t* b = r + i / 32 * 34;
        out[(size_t)blockIdx.x * D + i] = __half2float(*(const __half*)b) * (float)(int8_t)b[2 + i % 32];
    }
}

}   // namespace

void m5n_read(const float* R, const float* lg, const float* w, float eps, float* out, int T, cudaStream_t st) {
    cu_launch(k_read, T, 256, 0, st, R, (const int*)nullptr, lg, w, eps, out);
}

void m5n_read_q8(const float* R, const float* lg, const float* w, float eps, float* out, int8_t* aq, float* as, int T, cudaStream_t st) {
    cu_launch(k_read_q8, T, 256, 0, st, R, (const int*)nullptr, lg, w, eps, out, aq, as);
}

void m5n_read_rows(const float* R, const int* idx, const float* lg, const float* w, float eps, float* out, int n, cudaStream_t st) {
    cu_launch(k_read, n, 256, 0, st, R, idx, lg, w, eps, out);
}

void m5n_read_rows_q8(const float* R, const int* idx, const float* lg, const float* w, float eps, float* out, int8_t* aq, float* as, int n,
                      cudaStream_t st) {
    cu_launch(k_read_q8, n, 256, 0, st, R, idx, lg, w, eps, out, aq, as);
}

void m5n_write(float* R, const float* y, const float* y2, const float* wl, const float* rl, int T, cudaStream_t st) {
    cu_launch(k_write, dim3(D / 256, T), 256, 0, st, R, y, y2, wl, rl);
}

void m5n_gdp_prep(float* q, float* k, float* v, float* tail, size_t tstride, const float* wq, const float* wk, const float* wv, int T,
                  const Meta* m, cudaStream_t st, float* scratch) {
    if (T >= PT_PREP && scratch) {
        const int nt = (T + PT_PREP - 1) / PT_PREP;
        cu_launch(k_gdp_prep_save, dim3(GH + GH * GN + (GH * GN * GV) / 128, nt), 128, 0, st, q, k, v, tail, tstride, scratch, m);
        cu_launch(k_gdp_prep_tile, dim3(GH + GH * GN + (GH * GN * GV) / 128, nt), 128, 0, st, q, k, v, wq, wk, wv, scratch, m);
        return;
    }
    cu_launch(k_gdp_prep, dim3(GH + GH * GN + (GH * GN * GV) / 128, segs(T)), 128, 0, st, q, k, v, tail, tstride, wq, wk, wv, m);
}

void m5n_gdp(const float* q, const float* k, const float* v, const float* a, const float* b, const float* A_log, const float* dtb, void* S,
             int sfmt, size_t sstride, float* y, int T, const Meta* m, cudaStream_t st, float* scratch) {
    if (T >= 64 && scratch) {
        // Tensor-Core WY chunked GDP: <= 18.14 MiB scratch (fits inside 24 MiB yd buffer)
        const int ncp = WY_PMAX / WY_C;
        __half* W_buf = (__half*)scratch;
        float* U_buf = (float*)(W_buf + (size_t)ncp * GH * WY_M * GK);
        float* G_buf = U_buf + (size_t)ncp * GH * WY_M * GV;
        for (int p0 = 0; p0 < T; p0 += WY_PMAX) {
            const int plen = T - p0 < WY_PMAX ? T - p0 : WY_PMAX;
            const int nc = (plen + WY_C - 1) / WY_C;
            cu_launch(k_gdp_wy1_tc, dim3(nc, GH), 128, 0, st, k, v, a, b, A_log, dtb, W_buf, U_buf, G_buf, p0, plen, m);
            if (sfmt == 1)
                cu_launch(k_gdp_wy2_tc<1>, GH * 4, 128, 0, st, q, k, W_buf, U_buf, G_buf, S, sstride, y, p0, plen, m);
            else if (sfmt == 2)
                cu_launch(k_gdp_wy2_tc<2>, GH * 4, 128, 0, st, q, k, W_buf, U_buf, G_buf, S, sstride, y, p0, plen, m);
            else
                cu_launch(k_gdp_wy2_tc<0>, GH * 4, 128, 0, st, q, k, W_buf, U_buf, G_buf, S, sstride, y, p0, plen, m);
            cu_launch(k_gdp_wy3_tc, dim3(nc, GH), 128, 0, st, q, k, U_buf, G_buf, y, p0, plen, m);
        }
        return;
    }
    if (T >= 16) {
        const dim3 g(GH * (GV / 8), segs(T));
        if (sfmt == 1)
            cu_launch(k_gdp_warp<1>, g, 128, 0, st, q, k, v, a, b, A_log, dtb, S, sstride, y, m);
        else if (sfmt == 2)
            cu_launch(k_gdp_warp<2>, g, 128, 0, st, q, k, v, a, b, A_log, dtb, S, sstride, y, m);
        else
            cu_launch(k_gdp_warp<0>, g, 128, 0, st, q, k, v, a, b, A_log, dtb, S, sstride, y, m);
        return;
    }
    const dim3 g(GH * (GV / GJ), segs(T));
    if (sfmt == 1)
        cu_launch(k_gdp<1>, g, GJ * GG, 0, st, q, k, v, a, b, A_log, dtb, S, sstride, y, m);
    else if (sfmt == 2)
        cu_launch(k_gdp<2>, g, GJ * GG, 0, st, q, k, v, a, b, A_log, dtb, S, sstride, y, m);
    else
        cu_launch(k_gdp<0>, g, GJ * GG, 0, st, q, k, v, a, b, A_log, dtb, S, sstride, y, m);
}

void m5n_gate_norm(const float* o, const float* z, const float* w, float eps, float* y, int T, cudaStream_t st) {
    cu_launch(k_gate_norm, blocks((size_t)T * GH, 8), 256, 0, st, o, z, w, eps, y, T * GH);
}

void m5n_gate_norm_q8(const float* o, const float* z, const float* w, float eps, int8_t* aq, float* as, int T, cudaStream_t st) {
    cu_launch(k_gate_norm_q8, blocks((size_t)T * GH, 8), 256, 0, st, o, z, w, eps, aq, as, T * GH);
}

void m5n_gemvf2(const float* W1, int N1, float* Y1, const float* W2, int N2, float* Y2, const float* X, int M, int K, cudaStream_t st) {
    const int tot = N1 + (W2 ? N2 : 0);
    if (M <= 1)
        cu_launch(k_gemvf2_f32<1>, tot, 256, 0, st, W1, N1, Y1, W2, N2, Y2, X, M, K);
    else if (M <= 2)
        cu_launch(k_gemvf2_f32<2>, tot, 256, 0, st, W1, N1, Y1, W2, N2, Y2, X, M, K);
    else if (M <= 4)
        cu_launch(k_gemvf2_f32<4>, tot, 256, 0, st, W1, N1, Y1, W2, N2, Y2, X, M, K);
    else
        cu_launch(k_gemvf2_f32<8>, tot, 256, 0, st, W1, N1, Y1, W2, N2, Y2, X, M, K);
}

void m5n_kv_put(const float* k, const float* v, const float* ik, void* pages, int kvt, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_kv_put, T, 128, 0, st, k, v, ik, pages, kvt, m);
}

void m5n_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0, int nq, const Meta* m,
                   cudaStream_t st) {
    if (nq <= 2) {
        const unsigned gx = blocks(cap, IT1);
        cu_launch(k_idx_score1, dim3(gx < 256u ? gx : 256u, nq), 256, 0, st, q, w, pages, kvt, sc, cap, t0, m);
    } else {
        cu_launch(k_idx_score, dim3(blocks(cap, IT), blocks(nq, IQ)), 256, 0, st, q, w, pages, kvt, sc, cap, t0, nq, m);
    }
}

void m5n_idx_top(const float* sc, int cap, int* sel, int t0, int nq, const Meta* m, cudaStream_t st) {
    cu_launch(k_idx_top, nq, 1024, 0, st, sc, cap, sel, t0, m);
}

void m5n_attn(const float* q, const void* pages, const int* sel, int kvt, float* out, float* part, int T, const Meta* m, cudaStream_t st) {
    // key splits: decode-sized steps fill the GPU (T ns <= 256: M5N_PART)
    const int ns = T <= 2 ? NSPLIT : T <= 4 ? 16 : T <= 8 ? 8 : T <= 64 ? 4 : T <= 128 ? 2 : 1;
    static const bool set_smem = [] {
        cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(AttnMem));
        return true;
    }();
    (void)set_smem;
    cu_launch(k_attn, dim3(1, T, ns), 256, sizeof(AttnMem), st, q, pages, sel, kvt, out, part, m);
    if (ns > 1)
        cu_launch(k_attn_join, T * AH, AD, 0, st, part, out, ns);
}

void m5n_layernorm(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps, cudaStream_t st) {
    cu_launch(k_layernorm, rows, 256, 0, st, x, w, b, y, n, eps);
}

void m5n_layernorm_q8(const float* x, const float* w, const float* b, int8_t* aq, float* as, int rows, int n, float eps, cudaStream_t st) {
    cu_launch(k_layernorm_q8, rows, 256, 0, st, x, w, b, aq, as, n, eps);
}

void m5n_route(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
               int* rows, int* pos, int* nmiss, cudaStream_t st) {
    if (T <= 16) {
        cu_launch(k_route_fused, 1, NE, 0, st, lg, b, scale, T, ids, wts, slot, ng, gslot, off, rows, pos, nmiss);
    } else {
        cu_launch(k_topk, blocks((size_t)T * 32, 128), 128, 0, st, lg, b, scale, T, ids, wts);
        cu_launch(k_moe_plan, 1, NE, 0, st, ids, slot, T * MK, ng, gslot, off, rows, pos, nmiss);
    }
}

void m5n_moe_plan(const int* ids, const int* slot, int T, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss, cudaStream_t st) {
    if (T > MTX)
        cu_launch(k_moe_plan_large, 1, NE, 0, st, ids, slot, T * MK, 0, NE, ng, gslot, off, rows, pos, nmiss);
    else
        cu_launch(k_moe_plan, 1, NE, 0, st, ids, slot, T * MK, ng, gslot, off, rows, pos, nmiss);
}

void m5n_moe_plan_range(const int* ids, const int* slot, int T, int slot_lo, int slot_hi, int* ng, int* gslot, int* off, int* rows, int* pos,
                        int* nmiss, cudaStream_t st) {
    cu_launch(k_moe_plan_large, 1, NE, 0, st, ids, slot, T * MK, slot_lo, slot_hi, ng, gslot, off, rows, pos, nmiss);
}

void m5n_relu2(const float* x, float* h, size_t n, float c, cudaStream_t st) {
    cu_launch(k_relu2, blocks(n, 256), 256, 0, st, x, h, n, c);
}

void m5n_relu2_q8(const float* x, int8_t* aq, float* as, size_t n, float c, cudaStream_t st) {
    cu_launch(k_relu2_q8, blocks(n, 256), 256, 0, st, x, aq, as, n, c);
}

void m5n_relu2_moe_q8(const float* x, int8_t* aq, float* as, const int* ng, const int* goff, int max_rows, int row_w, float c, cudaStream_t st) {
    cu_launch(k_relu2_moe_q8, blocks((size_t)max_rows * row_w, 256), 256, 0, st, x, aq, as, ng, goff, row_w, c);
}

void m5n_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st, bool accum) {
    cu_launch(k_moe_gather, T, DL / 4, 0, st, yd, pos, wts, yg, T, accum ? 1 : 0);
}

void m5n_latent_norm(const float* yg, const float* yr, const int* nmiss, const float* w, float eps, float* out, int T, cudaStream_t st) {
    cu_launch(k_latent_norm, T, 256, 0, st, yg, yr, nmiss, w, eps, out);
}

void m5n_latent_norm_q8(const float* yg, const float* yr, const int* nmiss, const float* w, float eps, int8_t* aq, float* as, int T,
                        cudaStream_t st) {
    cu_launch(k_latent_norm_q8, T, 256, 0, st, yg, yr, nmiss, w, eps, aq, as);
}

void m5n_embed_q8(const uint8_t* table, const int* ids, int n, float* out, cudaStream_t st) {
    cu_launch(k_embed_q8, n, 256, 0, st, table, ids, out);
}
