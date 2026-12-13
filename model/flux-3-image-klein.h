#pragma once
// FLUX 3 Image Klein: a step-distilled flow-matching transformer (16 steps, no guidance) with Qwen3-VL 4B as its text encoder
// and the FLUX.2 VAE
#include "info.h"

inline constexpr ImageInfo flux3_klein = {
    .id = "flux3k",
    .name = "FLUX 3 Image Klein",
    .stem = "FLUX-3-Image-Klein",
    .arch = ImageArch::FLUX3,
    .width = 3072,
    .layers = 28,
    .steps = 16,
};
