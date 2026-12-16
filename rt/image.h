#pragma once
// Image generation beside the language model (RUNTIME.md 2.8): what an image model provides (rt/flux.h), as pieces of GPU work
// short enough to run between a language model's kernels on the same stream.
#include "../src/std.h"
#include <functional>
#include "../model/info.h"
#include "lora.h"
#include "mem.h"

namespace img {

// an image to make
struct Task {
    uint32_t id = 0;       // the request's
    uint64_t client = 0;   // who asked (rt/net.h)
    vector<int> prompt;   // the text encoder's tokens
    int w = 1024, h = 1024;
    int steps = 16;
    int previews = 0;   // pictures of the unfinished image on the way
    float from = 1;     // where on the way from noise to picture its steps start (FLUX 3's sigma)
    int dream = 0;      // a frame of Residual view (rt/dream.h): 1 a new picture, 2 from the last one
    int upto = 0;       // dream: the tokens its sequence had run
    uint64_t seed = 0;
    vector<float> noise;   // the initial latents instead of the seed's (tests)

    int phase = 0;   // its next phase
    bool cancelled = false;
    uint64_t t0 = 0;   // taken from the queue (ns)
};

// about a millisecond of an image's work on one of its GPU's streams. The compute pieces run in order; a copy waits for the
// compute piece `after` (its index in the phase, -1: none), and the piece after a copy for the copy
struct Piece {
    Kind kind = K_DENOISE;
    int layer = -1;
    function<void(cudaStream_t)> run;
    int stream = 0;   // 0 compute, 1 host to device
    int after = -1;
    uint32_t bytes = 0;
};

struct Model {
    static constexpr int SIDE = 8192;   // a picture's longest side: rows of it fit the decoder's strips

    int dev = 0;            // its GPU
    int max_px = 1 << 20;   // the largest image (sizes the workspace)
    int max_text = 0;       // prompt tokens at most
    size_t lora_min = 0;    // bytes of the workspace LoRAs have at least
    Space* lora_host = nullptr;   // pinned RAM for them, reserved as they come
    int distilled = 0;      // the steps of a distillation LoRA in force, without guidance (0: none; rt/lora.h)

    virtual ~Model() = default;
    virtual bool load(const string& package, bool direct) = 0;   // the manifests
    virtual size_t bytes() = 0;                                  // of VRAM
    virtual size_t host_bytes() = 0;                             // of pinned RAM
    virtual void place(Space* gpu, Space* host) = 0;             // the buffers and weights

    // the phases of an image: the prompt, then a step each, with the picture after the last one (and after some, previews)
    virtual int phases(const Task& t) = 0;
    virtual vector<Piece> plan(Task& t) = 0;             // of phase t.phase
    virtual const uint8_t* picture(const Task& t) = 0;   // the RGB bytes the last planned phase made, or null

    // LoRAs, as listed (rt/lora.h): the bytes of the workspace they take (SIZE_MAX: not for this model), those there are for them,
    // and a list into force, between images (false: why not; a set that does not fit leaves the last one)
    virtual size_t lora_bytes(const string& list) = 0;
    virtual size_t lora_room() = 0;
    virtual bool loras(const string& list, string& error) = 0;

    bool valid(const Task& t) const {
        return !t.prompt.empty() && (int)t.prompt.size() <= max_text && std::min(t.w, t.h) >= 64 && std::max(t.w, t.h) <= SIDE &&
               t.w % 16 == 0 && t.h % 16 == 0 && (int64_t)t.w * t.h <= max_px && t.steps >= 1 && t.steps <= 100 && t.previews >= 0;
    }
};

}   // namespace img
