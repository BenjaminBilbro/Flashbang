#pragma once
// A supported model: its identity, its packages' names and its shape. One header per model in this folder, listed in
// models.h. The engine recognizes a loaded package by its architecture, width and layer count (find_model).

// The engine code that runs a model
enum class Arch {
    QFN,     // rt/qfn.h: GDN / attention hybrid with routed experts, n-gram embeddings and hyper-connections (qwen4exp)
    DENSE,   // rt/dense.h: GDN / attention hybrid with a SwiGLU FFN (llama.cpp's qwen35)
    DSF,     // rt/dsf.h: sparse latent attention with routed experts, Engram n-grams and hyper-connections (deepseek41)
    INK,     // rt/ink.h: a looped MoE with relative-position attention and short convolutions (inkling2_loop)
    GLM,     // rt/glm.h: KDA / sparse latent attention hybrid with routed experts and hyper-connections (glm5-next)
    M5N,     // rt/m5n.h: gated delta product / sparse MQA hybrid with latent routed experts and a wide residual (mistral5n)
};

// QFN and DENSE: 3 of 4 layers GDN, every 4th gated attention; GDN 16 k heads of 128, attention heads of 256.
// DSF: model/deepseek-v4.1-flash.h. INK: model/inkling-2-mini.h. GLM: model/glm-5.3-flash.h. M5N: model/mistral-5-nano.h.
struct Shape {
    int width;           // residual width (one branch of QFN's residual)
    int layers;          // main layers, without the MTP layer
    int ffn;             // FFN width (QFN: of one expert)
    int gdn_v_heads;     // GDN value heads
    int attn_heads;      // attention query heads
    int attn_kv_heads;   // attention key / value heads
    int vocab;           // vocabulary (rows of the embedding and of the lm head)
};

struct ModelInfo {
    const char* id;        // short name: the front end's --model and tray menu, tool/model_zip.py's tier
    const char* name;      // display name
    const char* stem;      // its packages' names: <stem>-<quant>.flashbang.zip (Q2, Q3, Q4)
    Arch arch;
    Shape shape;
    int image_pad;   // the tokenizer's <|image_pad|>: an image's tokens in a prompt
    // its own defaults, "key value; ..": over the engine's, under the file's and its section's (rt/config.h)
    const char* defaults = "";
    const char* was = "";   // the stem of an older release's packages: they run until an update replaces them
};

// The engine code that runs an image model
enum class ImageArch {
    FLUX3,   // rt/flux.h: a flow-matching transformer over VAE latents, with a language model's layers as the text encoder
    MOSS,    // rt/moss.h: the same, with a language model's last hidden states as its text and guidance by a second pass
};

// an image model: text to images, beside a language model or alone (rt/image.h)
struct ImageInfo {
    const char* id;     // as ModelInfo's
    const char* name;
    const char* stem;
    ImageArch arch;
    int width;    // the transformer's width
    int layers;   // its joint blocks
    int steps;    // denoising steps an image
};
