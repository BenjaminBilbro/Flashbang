#pragma once
// Mistral 5 Nano (M5N, mistralai/NemoChonk-Nano-95B-A7B-Preview; packages converted from Mistral's checkpoint by
// tool/m5n_pack.py, arch "mistral5n"): 95B MoE, 7B active a token, a 1M context. Its shape is compile time: rt/m5n.h
// sizes its buffers and kernels from it.
#include "info.h"

namespace m5n {

constexpr int D = 3072;               // width of one residual stream
constexpr int NR = 3;                 // residual streams (the wide residual)
constexpr int DR = D * NR;            // the residual, floats per token
constexpr int NL = 40;                // blocks: a mixer and the FFN after it, if any
// per block: the mixer (M gated delta product, * sparse MQA) and the FFN (E latent MoE, - dense, . none)
constexpr const char* MIXERS = "MMM*MMM*MMMM*MMMM*MMMM*MMMM*MMMM*MMM*MMM";
constexpr const char* FFNS = "--.EEE.EEEE.EEEE.EEEE.EEEE.EEEE.EEE.EE--";
constexpr int NE = 512;               // routed experts
constexpr int TOPK = 10;              // experts per token
constexpr int FF = 4096;              // FFN width of an expert (and of the shared expert)
constexpr int DL = 768;               // the routed experts' latent width
constexpr int DFF = 12288;            // FFN width of a dense block
constexpr int GH = 24, GK = 128, GV = 64, GN = 3;   // GDP heads, k and v head sizes, Householder steps a token
constexpr int GQ = GH * GK, GKW = GH * GN * GK, GVW = GH * GN * GV, GO = GH * GV;   // q, k, v, output widths
constexpr int AH = 16, AD = 256;      // MQA heads over one K and V head, head size
constexpr int IH = 4, ID = 128;       // indexer heads, head size
constexpr int ITOP = 2048;            // positions a query keeps once it sees more
constexpr int NV = 262144;            // vocabulary
constexpr bool is_attn(int l) { return MIXERS[l] == '*'; }
constexpr bool is_moe(int l) { return FFNS[l] == 'E'; }
constexpr bool is_dense(int l) { return FFNS[l] == '-'; }
constexpr int attn_before(int l) { return l ? attn_before(l - 1) + is_attn(l - 1) : 0; }   // attention blocks below l
constexpr int gdp_before(int l) { return l - attn_before(l); }
constexpr int NATT = attn_before(NL), NGDP = NL - NATT;

}   // namespace m5n

inline constexpr ModelInfo mistral5_nano = {
    .id = "m5n",
    .name = "Mistral 5 Nano",
    .stem = "Mistral-5-Nano",
    .arch = Arch::M5N,
    .shape = { m5n::D, m5n::NL, m5n::FF, m5n::GH, m5n::AH, 1, m5n::NV },
    .image_pad = 10,
    .defaults = "mtp 0",   // its drafts pay only for one or two streams, and their VRAM costs experts at any load
};
