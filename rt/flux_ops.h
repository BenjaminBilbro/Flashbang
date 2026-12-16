#pragma once
// The image models' GPU ops (rt/flux.cu; rt/flux.h, rt/moss.h and rt/dit.h launch them): the transformers' and FLUX 3's text
// encoder's attention with heads of 128, adaptive norms, and the VAE decoder's convolutions over f16 images in [pixel][channel]
// order.
#include "../src/std.h"
#include <cstdint>
#include <cuda_runtime_api.h>

// y = LayerNorm(x) (1 + scale) + shift, rows r0 .. r1 - 1 of x [.][n] into y [r1 - r0][n]. mod: [shift | scale | ..] of n
// floats each, modt that of the rows before split
void op_adaln(const float* x, const float* mod, const float* modt, int split, float* y, int r0, int r1, int n, cudaStream_t st);
// x [rows r0 ..][n] += y [r1 - r0][n], times the gate at mod + 2 n (modt's before split); mod null: no gate
void op_add_gated(float* x, const float* y, const float* mod, const float* modt, int split, int r0, int r1, int n, cudaStream_t st);
// y [rows][n] = silu(x[0 .. n - 1]) x[n .. 2 n - 1] of each row of x [rows][2 n]
void op_swiglu_halves(const float* x, float* y, int rows, int n, cudaStream_t st);
// MOSS-Image's (rt/moss.h): y = RMSNorm(x) w (1 + scale) + shift, rows r0 .. r1 - 1 of x [.][n] into y [r1 - r0][n], mod
// [shift | scale] of n floats each
void op_rms_mod(const float* x, const float* w, const float* mod, float* y, int r0, int r1, int n, cudaStream_t st);
// y [rows][n] = SiTU(h, g) = 4 tanh(g / 4) sigmoid(g) 25 tanh(h / 25), rows of h and g ldh and ldg floats apart
void op_situ(const float* h, int ldh, const float* g, int ldg, float* y, int rows, int n, cudaStream_t st);
// x [rows][n] += b [n]
void op_bias(float* x, const float* b, int rows, int n, cudaStream_t st);
// heads of 128 of x [rows][heads][128]: RMSNorm with weights w, then the rotary embedding with the row's 64 (cos, sin) in
// rot [rows][64][2] (pairs (2 i, 2 i + 1), or (i, i + 64) with half); w null: a conversion only
void op_head_norm(const float* x, const float* w, const float* rot, bool half, void* y, int rows, int heads, cudaStream_t st);
// attention of query rows r0 .. r1 - 1 of q [.][heads][128] over the n rows of k and v [.][kvh][128] (causal: those up to the
// query's own), f16 in, out [r1 - r0][heads][128] f32
void op_attn128(const void* q, const void* k, const void* v, float* out, int r0, int r1, int n, int heads, int kvh, bool causal,
                cudaStream_t st);
// x += a y
void op_axpy(float* x, const float* y, float a, size_t n, cudaStream_t st);

// ---- the VAE decoder: X [h][w][c] f16, rows of an image at their absolute index
// latent tokens [h / 2][w / 2][128] f32, times sd plus mean per channel, as an image of [h][w][32]
void op_unpatch(const float* x, const float* mean, const float* sd, void* y, int h, int w, cudaStream_t st);
// Y rows y0 .. y1 - 1 of [h][w][co] = (add: +=) the ks x ks (1 or 3) convolution, zeros outside, of X [h][w][ci] (up: of
// [h / 2][w / 2][ci] doubled in size), W f16 [co][ks][ks][ci]; co % 64 == 0, ci % 32 == 0
void op_conv(const void* X, const void* W, const float* b, void* Y, int y0, int y1, int h, int w, int ci, int co, int ks, bool up, bool add,
             cudaStream_t st);
// GroupNorm (32 groups) over the n pixels of X: stat[32] (mean, 1 / sd), part: 64 floats of scratch per 1024 pixels
void op_gn_stat(const void* X, size_t n, int c, float* part, float* stat, cudaStream_t st);
// and its application to n values from X, with silu SiLU after it
void op_gn(const void* X, void* Y, const float* stat, const float* w, const float* b, size_t n, int c, bool silu, cudaStream_t st);
// softmax of the first n of each row of s [rows][np] (times scale) over its largest value, 0 after them; sum: each row's sum
void op_softmax_rows(const float* s, void* p, float* sum, int rows, int n, int np, float scale, cudaStream_t st);
// y [c][n] = x [n][c] transposed, f16
void op_transpose(const void* x, void* y, int n, int c, cudaStream_t st);
// y (f16) = x / sum of its row
void op_div_rows(const float* x, const float* sum, void* y, int rows, int c, cudaStream_t st);
// RGB bytes from the first 3 of x [n][c] f16 in [-1, 1]
void op_rgb(const void* x, int c, uint8_t* y, size_t n, cudaStream_t st);
