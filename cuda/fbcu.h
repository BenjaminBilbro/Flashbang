#pragma once
// CUDA GEMM over GGUF-style weights: C[M x N] (f32) = A[M x K] * W[N x K]^T. C++17 (nvcc 11.2 host side).
// A is f32, quantized on the GPU to int8 for weight type w (cu_quant: one scale per 32, or per span of one float
// weight scale, up to 256 for K-quants / IQ), then cu_gemm multiplies it with the raw weight blocks.
// Type ids are fb::Type values (src/common.h).
#include "../src/std.h"
#include <cstddef>
#include <cstdint>

// q [M][K], s [M][K/32] (repeated over a scale group), m [M][K/G]: s * sum of q per min group G (16 or 32, types with mins)
struct CuAct {
    int8_t* q;
    float* s;
    float* m;
};

// CU_MMA32: the MMA in tiles of 32 rows; CU_FEW: cu_gemm_few's activations (cu_quant); CU_FP4: cu_fp4's, with the activations
// from cu_quant with the same path; CU_GROUPED: cu_mma_grouped's activations (cu_quant)
enum CuPath { CU_AUTO, CU_MMA, CU_GEMV, CU_MMA32, CU_FEW, CU_FP4, CU_GROUPED };

// up to 4 matrices of one type, K and row size that multiply the same activations: N[i] x K at W[i] into C[i] (N 0: none)
struct CuMats {
    const uint8_t* W[4];
    float* C[4];
    int N[4];
};

bool cu_supported(int w);                                      // weight type w has a GPU kernel
void cu_init();                                                // on each device before use: the IQ codebooks, the split-K workspace
void cu_quant(int w, const float* A, int M, int K, CuAct a, int path = CU_AUTO);   // M * K % 256 == 0
int cu_act(int w);   // the activation format cu_quant writes for w: types with equal values can share one cu_quant
// path CU_AUTO: GEMV for M <= 8, else tensor-core MMA. W: 16-byte aligned, 16 bytes of readable tail padding.
void cu_gemm(int w, const uint8_t* W, size_t ldw, CuAct a, float* C, int M, int N, int K, int path);
// up to 4 matrices of one type and K over the same pre-quantized activations in one GEMV launch (M <= 8; falls back to cu_gemm for M > 8)
void cu_gemv_multi(int w, const CuMats& ms, size_t ldw, CuAct a, int M, int K);
// up to 64 rows on the tensor cores, up to 8 in about the time of one: q2_K, q4_K, q6_K and the IQ types but iq4_nl,
// K % 512 == 0, the activations from cu_quant with path CU_FEW (the same for all these types). cu_few: it takes M rows
// of type w no slower than the GEMV (q4_K and q6_K from 1 row, q2_K, iq3_s and iq4_xs from 2, the others from 3)
bool cu_few(int w, int M, int K);
void cu_gemm_few(int w, const CuMats& ms, size_t ldw, CuAct a, int M, int K);
// grouped GEMV (MoE): group g < *ng (device; launched for gmax groups) multiplies W + gslot[g] * wstride (N rows of
// ldw bytes) with the activation rows of positions off[g] .. off[g + 1] (rows[p], or p if rows is null) into C[p][N]
void cu_gemv_grouped(int w, const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows,
                     int gmax, CuAct a, float* C, int N, int K);
// the same on the tensor cores (for prompt-sized steps; N % 128 == 0), with cu_quant's CU_GROUPED activations: k_mma with groups
// of up to 16 rows in a tile of 16, larger ones in tiles of 32, or k_fp4 (cu_fp4). rmax bounds the groups' rows together.
// tiles: cu_mma_tiles' (2 + gmax + rmax / 8 ints), the same where cu_fp4 is
void cu_mma_tiles(int w, int K, const int* ng, const int* off, int gmax, int* tiles);
void cu_mma_grouped(int w, const uint8_t* W, size_t ldw, size_t wstride, const int* tiles, const int* gslot, const int* off,
                    const int* rows, int gmax, int rmax, CuAct a, float* C, int N, int K);
// whether weights of type w, K wide, run on this device's FP4 tensor cores: NVFP4, K % 256 == 0 up to 4096 (and N % 128 == 0), an sm_120
// in builds with sm_120a code. The activations are in 4 bits too (E2M1, a UE4M3 scale per 16 and a float per row), as
// cu_fp4_parts of them: 1, or 2 whose sum is about as exact as int8 (q [M][parts][K / 2], m [M][parts][K / 16] bytes,
// s [M][parts]); 0: off, NVFP4 as the other types
extern int cu_fp4_parts;
bool cu_fp4(int w, int K);
