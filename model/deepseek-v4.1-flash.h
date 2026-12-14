#pragma once
// DeepSeek V4.1 Flash (DSF; the 1214 checkpoint, 1017 in the older packages): 552B MoE, 16B active a token, with 197B of
// Engram n-gram tables. Its shape is compile time: rt/dsf.h sizes its buffers and kernels from it. The attention layout
// (compress ratios, KV / index sources) is read from the package and checked against the layout below.
#include "info.h"

namespace dsf {

constexpr int D = 5120;               // width of one residual copy
constexpr int NB = 4;                 // residual copies (hyper-connections)
constexpr int DR = D * NB;            // the residual, floats per token
constexpr int NL = 40;                // layers
constexpr int NE = 384;               // routed experts
constexpr int TOPK = 6;               // experts per token
constexpr int FF = 2304;              // FFN width of an expert (and of the shared expert)
constexpr int AH = 64;                // attention heads, over one shared latent (K = V)
constexpr int AD = 512;               // head and latent size
constexpr int RD = 64;                // rotary dims: the last of each head
constexpr int QR = 1280;              // q low rank
constexpr int OG = 8, OR = 1024;      // output projection: groups of 8 heads, rank a group
constexpr int WIN = 128;              // sliding window (the token itself and the 127 before it)
constexpr int IH = 32, ID = 128;      // indexer heads, head size
constexpr int ITOP = 512;             // compressed positions a query keeps
constexpr int CBS = 8, CTOP = 2048;   // candidate blocks: compressed positions a block, blocks a query keeps
constexpr int NV = 129280;            // vocabulary
constexpr int NG = 2;                 // Engram layers
constexpr int NGH = 24;               // Engram rows a token and layer: n-grams 2 .. 4, 8 heads each
constexpr int ED = 256;               // Engram row width
constexpr int MIX = (2 + NB) * NB;    // hyper-connection coefficients a sublayer: pre, post, comb

}   // namespace dsf

inline constexpr ModelInfo deepseek41_flash = {
    .id = "dsf",
    .name = "DeepSeek V4.1 Flash",
    .stem = "DeepSeek-V4.1-Flash",
    .arch = Arch::DSF,
    .shape = { dsf::D, dsf::NL, dsf::FF, 0, dsf::AH, 1, dsf::NV },
    .image_pad = 129264,
    .defaults = "ngram_dram_mib 8192",   // a larger Engram row cache
    .was = "DeepSeek-V4.1-Flash-1017",
};
