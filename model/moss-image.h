#pragma once
// MOSS-Image: a flow-matching transformer (42 blocks) with Qwen3.5 9B as its text encoder and the FLUX.2 VAE; its steps
// with guidance (a distillation LoRA's own without, rt/moss.h)
#include "info.h"

inline constexpr ImageInfo moss_image = {
    .id = "moss",
    .name = "MOSS-Image",
    .stem = "MOSS-Image",
    .arch = ImageArch::MOSS,
    .width = 3072,
    .layers = 42,
    .steps = 28,
};
