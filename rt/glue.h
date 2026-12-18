#pragma once
// CPU glue between the big kernels: sampling scans over the logits, SwiGLU and the weighted sum of the CPU experts,
// activation quantization. rt/glue.cpp is compiled once per ISA (baseline, AVX2); g_glue is the best one this CPU runs.
#include "../src/std.h"
#include <cstddef>
#include <cstdint>

struct Glue {
    const char* isa;
    int (*argmax)(const float* x, int n);                                // first index of the maximum
    float (*max)(const float* x, int n);                                 // the maximum
    int (*above)(const float* x, int n, float thr, int* idx, int cap);   // indices with x >= thr (up to cap), the count
    int (*topk)(const float* x, int n, int k, int* idx);                 // the k best (k <= 256), best first
    void (*silu_mul)(const float* g, const float* u, float* h, int n);   // h = silu(g) * u
    void (*relu2_tanh)(const float* x, float* h, int n, float clamp);    // h = max(clamp * tanh(x / clamp), 0)^2
    void (*axpy)(float* y, const float* x, float a, int n);              // y += a * x
    void (*quant)(int type, const float* x, uint8_t* d, int n);          // one activation row to Q8_K or Q8_0
    void (*to_half)(const float* x, uint16_t* d, int n, bool bf);        // f32 -> f16 / bf16
    void (*from_half)(const uint16_t* x, float* d, int n, bool bf);      // f16 / bf16 -> f32
};
Glue glue_base();
Glue glue_avx2();
extern Glue g_glue;   // defined in main.cpp (a baseline TU)
