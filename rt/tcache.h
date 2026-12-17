#pragma once
// TensorCache: named static tensors with a residency (space + pointer), loaded from a ZIP or raw tree (RUNTIME.md 6.2).
// Places the dense weights only: GPU d holds layers bnd[d] to bnd[d + 1] - 1, the last also the head. token_embd
// stays in host memory (the CPU embeds).
#include "../src/std.h"
#include "core.h"
#include "lanes.h"
#include "mem.h"
#include "model.h"
#include "ops.h"
#include <algorithm>
#include <array>

// a placed tensor
struct TEntry {
    string name, path;
    size_t bytes = 0;
    int layer = -1;   // -1: not a layer's
    int gpu = 0;
    uint8_t* ptr = nullptr;   // its device copy
};

struct TensorCache {
    fbr::Model model;
    vector<TEntry> ents;                     // the dense tensors, in layer order
    vector<size_t> dense_bytes;              // per GPU
    static constexpr size_t CH = 8u << 20;   // the load staging ring: chunk bytes
    static constexpr size_t K = 8;           // ring slots per GPU
    fio::RowLru ngram;                       // rows of the n-gram table (per_layer_token_embd), read from its file on a miss

    static vector<uint8_t> gather(const fbr::Tensor& t, const vector<int>& rows) {
        heap::Scope scope(heap::Model);
        const size_t ld = t.nb1(), chunk = std::max<size_t>(1, CH / ld);
        vector<uint8_t> out(rows.size() * ld), buf(std::min(chunk, (size_t)t.ne[1]) * ld);
        vector<size_t> order(rows.size());
        for (size_t i = 0; i < rows.size(); ++i)
            order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rows[a] < rows[b]; });
        for (size_t i = 0; i < order.size();) {
            const size_t first = rows[order[i]], count = std::min(chunk, (size_t)t.ne[1] - first);
            if (first >= (size_t)t.ne[1] || !t.read(first * ld, count * ld, buf.data())) {
                fprintf(stderr, "cannot gather rows of %s\n", t.name.c_str());
                exit(1);
            }

            do {
                const size_t at = order[i++];
                memcpy(out.data() + at * ld, buf.data() + ((size_t)rows[at] - first) * ld, ld);
            } while (i < order.size() && (size_t)rows[order[i]] < first + count);
        }

        return out;
    }

    // a dense weight: on a GPU (not an expert or the token embedding); the experts of the layer nextn names too (an expert
    // model's nextn MTP layer, or M5N's MTP manifest, which run them all on the GPU)
    static inline string nextn;   // "blk.<n>.", "mtp." (empty: none)
    static bool dense(const string& name) {
        return (name.find("_exps") == string::npos || (!nextn.empty() && name.rfind(nextn, 0) == 0)) &&
               name.find("token_embd") == string::npos;
    }

    // each dense tensor to the GPU of its layer (bnd: each GPU's first layer, and the layer count)
    void assign(const vector<int>& bnd) {
        heap::Scope scope(heap::Model);
        ents.clear();
        const int ngpu = (int)bnd.size() - 1;
        dense_bytes.assign(ngpu, 0);
        for (auto& [name, t] : model.t) {
            if (!dense(name))
                continue;

            TEntry e;
            e.name = name;
            e.path = t.path;
            e.bytes = t.size;
            if (name.rfind("blk.", 0) == 0)
                e.layer = atoi(name.c_str() + 4);
            e.gpu = ngpu - 1;
            while (e.layer >= 0 && e.gpu > 0 && e.layer < bnd[e.gpu])
                e.gpu--;
            dense_bytes[e.gpu] += (e.bytes + 255) / 256 * 256;
            ents.push_back(e);
        }

        std::sort(ents.begin(), ents.end(),
                  [](const TEntry& a, const TEntry& b) { return a.layer != b.layer ? a.layer < b.layer : a.name < b.name; });
    }

    void place(vector<Space*>& vram) {
        for (auto& e : ents)
            e.ptr = vram[e.gpu]->alloc(e.bytes, "dense weights");
    }

    const TEntry* find(const string& name) const {
        for (auto& e : ents)
            if (e.name == name)
                return &e;
        return nullptr;
    }

    // the abliteration's edit of a sublayer's output (attn, ffn, shexp or engram of layer l), or none
    Edit edit(int l, const char* what) const {
        const TEntry* e = find("blk." + to_string(l) + "." + what + ".edit");
        return e ? Edit{ (const float*)e->ptr, (int)model.get(e->name).ne[1] } : Edit{};
    }

    // reads into a bounded pinned ring, uploads each chunk; a slot's next read waits for its previous upload
    Step* plan_load(Lane* io, vector<GpuLane*>& gpu, vector<uint8_t*>& ring, uint32_t id) {
        auto* s = new Step;
        s->id = id;
        s->wave = -1;
        s->t0 = now_ns();
        vector<Job*> last(gpu.size() * K, nullptr);   // per ring slot: its last upload
        vector<size_t> cnt(gpu.size(), 0);            // per GPU: chunks so far
        for (auto& e : ents) {
            for (size_t off = 0; off < e.bytes; off += CH) {
                const size_t n = std::min(CH, e.bytes - off), slot = cnt[e.gpu]++ % K;
                uint8_t* buf = ring[e.gpu] + slot * CH;
                Job* rd = add_job(s, io, K_LOAD, e.layer);
                rd->aux = (uint32_t)n;
                const fbr::Tensor* t = &model.get(e.name);
                rd->cpu = [t, off, n, buf](Job&, int) { t->read(off, n, buf); };
                if (Job* p = last[e.gpu * K + slot])
                    edge(p, rd);
                Job* up = add_job(s, gpu[e.gpu], K_COPY, e.layer, 1);
                up->what = C_WEIGHTS;
                uint8_t* dst = e.ptr + off;
                up->gpu = [dst, buf, n](Job&, void* st) { CK(cudaMemcpyAsync(dst, buf, n, cudaMemcpyHostToDevice, (cudaStream_t)st)); };
                up->aux = (uint32_t)n;
                edge(rd, up);
                last[e.gpu * K + slot] = up;
            }
        }

        return s;
    }

    // compares the head and tail of every placed tensor with its file
    int verify() {
        int bad = 0;
        std::array<uint8_t, 4096> a, b;
        for (auto& e : ents) {
            size_t n = std::min<size_t>(4096, e.bytes);
            for (size_t off : { (size_t)0, e.bytes - n }) {
                CK(cudaMemcpy(a.data(), e.ptr + off, n, cudaMemcpyDeviceToHost));
                if (!model.get(e.name).read(off, n, b.data()) || memcmp(a.data(), b.data(), n)) {
                    bad++;
                    fprintf(stderr, "mismatch in %s at %zu\n", e.name.c_str(), off);
                }
            }
        }

        return bad;
    }
};
