#pragma once
// Every supported model. To add one: a header in this folder, its entry here, its sources in tool/model_sources.json.
#include "qwen-3.8-flash-next.h"
#include "qwen-4-35b-a3b.h"
#include "qwen-3.8-27b.h"
#include "qwen-3.5-9b.h"
#include "deepseek-v4.1-flash.h"
#include "inkling-2-mini.h"
#include "glm-5.3-flash.h"
#include "mistral-5-nano.h"
#include "flux-3-image-klein.h"
#include "moss-image.h"
#include <cstdio>
#include <string>

inline constexpr const ModelInfo* kModels[] = {
    &qwen38_flash_next, &qwen4_35b, &qwen38_27b, &qwen35_9b, &deepseek41_flash, &inkling2_mini, &glm53_flash,
    &mistral5_nano
};

inline constexpr const ImageInfo* kImageModels[] = { &flux3_klein, &moss_image };

// the registered model with this architecture, width and layer count (null: not supported)
inline const ModelInfo* find_model(Arch arch, int width, int layers) {
    for (const ModelInfo* m : kModels)
        if (m->arch == arch && m->shape.width == width && m->shape.layers == layers)
            return m;
    return nullptr;
}

inline const ImageInfo* find_image_model(ImageArch arch, int width, int layers) {
    for (const ImageInfo* m : kImageModels)
        if (m->arch == arch && m->width == width && m->layers == layers)
            return m;
    return nullptr;
}

// the list for the front end (flashbang --mode models): [{"id", "name", "stem"}, ...], an image model's with "image": true, a
// model's with "was" where it has one
inline std::string models_json() {
    std::string j = "[";
    auto add = [&](const auto* m, const std::string& more) {
        if (j.size() > 1)
            j += ",";
        j += std::string("{\"id\":\"") + m->id + "\",\"name\":\"" + m->name + "\",\"stem\":\"" + m->stem + "\"" + more + "}";
    };
    for (const ModelInfo* m : kModels)
        add(m, *m->was ? std::string(",\"was\":\"") + m->was + "\"" : "");
    for (const ImageInfo* m : kImageModels)
        add(m, ",\"image\":true");

    return j + "]";
}
