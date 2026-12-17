// Mistral 5 Nano's vision encoder kernels (rt/m5n_vision.h): f16 activations, f32 sums and residual
#include "m5n_vision.h"
#include <cuda_fp16.h>

namespace {

constexpr int VP = 14, VD = 2048, VK = 608, VFF = 6144;   // patch side, width, a patch's values padded to 32, the SwiGLU's width

struct Clip {   // the pixels' normalization per channel
    float mean[3], sd[3];
};

unsigned blocks(size_t n, int b) {
    return (unsigned)((n + b - 1) / b);
}

__device__ float block_sum(float v) {
    __shared__ float s[32];
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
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

// patch i in merge order: its row and column
__device__ __forceinline__ void at(int i, int px, int& y, int& x) {
    const int g = i / 4, r = i % 4;
    y = g / (px / 2) * 2 + r / 2;
    x = g % (px / 2) * 2 + r % 2;
}

// a block per patch
__global__ void k_patches(const uint8_t* img, int w, Clip c, __half* out) {
    int y, x;
    at(blockIdx.x, w / VP, y, x);
    for (int f = threadIdx.x; f < VK; f += blockDim.x) {
        float v = 0;
        if (f < 3 * VP * VP) {
            const int ch = f / (VP * VP), ky = f / VP % VP, kx = f % VP;
            v = ((float)img[((size_t)(y * VP + ky) * w + x * VP + kx) * 3 + ch] / 255.f - c.mean[ch]) / c.sd[ch];
        }
        out[(size_t)blockIdx.x * VK + f] = __float2half(v);
    }
}

// a block of 256 per row
__global__ void __launch_bounds__(256) k_rms(const float* x, const float* w, __half* y, float eps) {
    const float* r = x + (size_t)blockIdx.x * VD;
    float v[VD / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < VD / 256; k++) {
        v[k] = r[threadIdx.x + k * 256];
        ss += v[k] * v[k];
    }

    const float rs = rsqrtf(block_sum(ss) / VD + eps);
#pragma unroll
    for (int k = 0; k < VD / 256; k++)
        y[(size_t)blockIdx.x * VD + threadIdx.x + k * 256] = __float2half(v[k] * rs * w[threadIdx.x + k * 256]);
}

__global__ void k_swiglu(const __half* gu, __half* h, float s, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = __half2float(gu[i / VFF * 2 * VFF + i % VFF]), u = __half2float(gu[i / VFF * 2 * VFF + VFF + i % VFF]);
        h[i] = __float2half(g / (1.f + expf(-g)) * u * s);
    }
}

__global__ void k_scale(__half* p, float s, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        p[i] = __float2half(__half2float(p[i]) * s);
}

// a thread per pair: (row of q or k, head, pair)
__global__ void k_rope(__half2* qk, int n, int px, float theta) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)2 * n * (VD / 2))
        return;

    const int p = (int)(i / (VD / 2) % n), j = (int)(i % 64), f = j < 32 ? 2 * j : 2 * (j - 32) + 1;   // f: the frequency
    int y, x;
    at(p, px, y, x);
    float s, c;
    sincosf((j < 32 ? y : x) * (1.f / powf(theta, f / 64.f)), &s, &c);
    const float2 v = __half22float2(qk[i]);
    qk[i] = __floats2half2_rn(v.x * c - v.y * s, v.x * s + v.y * c);
}

}   // namespace

void m5n_vis_patches(const uint8_t* img, int h, int w, const float* mean, const float* sd, void* out, cudaStream_t st) {
    Clip c;
    for (int i = 0; i < 3; i++) {
        c.mean[i] = mean[i];
        c.sd[i] = sd[i];
    }
    k_patches<<<(h / VP) * (w / VP), 256, 0, st>>>(img, w, c, (__half*)out);
}

void m5n_vis_rms(const float* x, const float* w, void* y, int rows, float eps, cudaStream_t st) {
    k_rms<<<rows, 256, 0, st>>>(x, w, (__half*)y, eps);
}

void m5n_vis_swiglu(const void* gu, void* h, int rows, float s, cudaStream_t st) {
    k_swiglu<<<blocks((size_t)rows * VFF, 256), 256, 0, st>>>((const __half*)gu, (__half*)h, s, (size_t)rows * VFF);
}

void m5n_vis_scale(void* p, size_t n, float s, cudaStream_t st) {
    k_scale<<<blocks(n, 256), 256, 0, st>>>((__half*)p, s, n);
}

void m5n_vis_rope(void* qk, int n, int px, float theta, cudaStream_t st) {
    k_rope<<<blocks((size_t)2 * n * (VD / 2), 256), 256, 0, st>>>((__half2*)qk, n, px, theta);
}
