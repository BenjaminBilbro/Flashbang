#pragma once
// The LoRAs of an image model (RUNTIME.md 2.8): y = W x + s B (A x). The front end reads their files' headers and lists what there
// is for the model (fe/src/loras.rs), as lines of text:
//   lora <strength> <file>
//   steps <n>    of that file: a distillation LoRA, for n steps without guidance
//   m <matrix> <K> <N> <rank> <scale> <A's type> <its offset in the file> <B's type> <its offset>    of that file: A [rank][K], B [N][rank]
#include "../src/std.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include "../src/common.h"
#include "../src/simd.h"

namespace img {

struct LoraPair {
    struct Part {
        fb::Type type = fb::T_F32;
        size_t at = 0;
    };

    int file = 0;
    string matrix;
    int K = 0, N = 0, rank = 0;
    float scale = 1;   // with the LoRA's strength
    Part a, b;
};

struct LoraSet {
    vector<string> files;
    vector<LoraPair> pairs;
    int steps = 0;   // a distillation LoRA's steps without guidance (0: none)

    bool parse(const string& text) {
        std::istringstream in(text);
        float strength = 1;
        for (string line; std::getline(in, line);) {
            std::istringstream s(line);
            string kind, ta, tb;
            s >> kind;
            if (kind == "lora") {
                string path;
                s >> strength >> std::ws;
                std::getline(s, path);
                files.push_back(path);
            } else if (kind == "steps" && !files.empty()) {
                s >> steps;
            } else if (kind == "m" && !files.empty()) {
                LoraPair p;
                s >> p.matrix >> p.K >> p.N >> p.rank >> p.scale >> ta >> p.a.at >> tb >> p.b.at;
                p.file = (int)files.size() - 1;
                p.scale *= strength;
                if (!s || p.rank < 1 || p.rank > 4096 || !type(ta, p.a.type) || !type(tb, p.b.type))
                    return false;

                pairs.push_back(p);
            }
        }

        return true;
    }

    static bool type(const string& s, fb::Type& t) {
        for (fb::Type x : { fb::T_F32, fb::T_F16, fb::T_BF16 })
            if (s == fb::kTypes[x].name) {
                t = x;
                return true;
            }

        return false;
    }

    std::ifstream open(int i) const { return std::ifstream(std::filesystem::path((const char8_t*)files[i].c_str()), std::ios::binary); }

    // rows x n values of a part, times k, as bf16 into d with ld values a row
    static bool read(std::ifstream& f, const LoraPair::Part& p, int rows, int n, float k, uint16_t* d, size_t ld) {
        const size_t e = fb::kTypes[p.type].bytes;
        vector<uint8_t> row(n * e);
        f.clear();
        f.seekg((std::streamoff)p.at);
        for (int r = 0; r < rows && f.read((char*)row.data(), row.size()); r++, d += ld)
            for (int i = 0; i < n; i++) {
                const uint16_t h = ((const uint16_t*)row.data())[i];
                float v;
                if (p.type == fb::T_F32)
                    v = ((const float*)row.data())[i];
                else if (p.type == fb::T_F16)
                    v = fbm::f16_soft(h);
                else
                    v = fbm::bf16(h);
                d[i] = fbm::to_bf16(v * k);
            }

        return (bool)f;
    }
};

}   // namespace img
