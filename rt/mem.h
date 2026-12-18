#pragma once
// Memory spaces with budgets and labeled allocations (RUNTIME.md 6.1). Static data uses a bump arena per space.
#include "../src/std.h"
#include "core.h"
#include <cuda_runtime_api.h>
#include <map>
#include "heap.h"

struct Space {
    string name;
    int device = -1;   // >= 0: VRAM of that GPU; -1 pinned host; -2 pageable host
    uint8_t* base = nullptr;
    size_t cap = 0, used = 0;    // bytes reserved, bytes allocated
    bool host_pinned = false;
    map<string, size_t> parts;   // label -> bytes
    map<string, size_t> counts;
    mutex mu;

    Space() = default;
    Space(const Space&) = delete;
    ~Space() { release(); }

    bool reserve(size_t n) {
        heap::Scope scope(heap::Arenas);
        release();
        lock_guard l(mu);
        if (!n)
            return true;

        if (device >= 0) {
            int cur;
            cudaGetDevice(&cur);
            cudaSetDevice(device);
            cudaError_t e = cudaMalloc((void**)&base, n);
            cudaSetDevice(cur);
            if (e != cudaSuccess)
                return false;
        } else if (device == -1) {
            // UVA: the same address on the GPUs
            if (cudaHostAlloc((void**)&base, n, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
                return false;
        } else
            base = (uint8_t*)heap::allocate(n);
        cap = n;
        return true;
    }

    // pin pageable host memory for zero-copy H2D DMA (best effort)
    bool pin() {
        lock_guard l(mu);
        if (host_pinned)
            return true;
        if (device != -2 || !base || !cap)
            return false;
        if (cudaHostRegister(base, cap, cudaHostRegisterPortable) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        host_pinned = true;
        return true;
    }

    // everything allocated from it goes; reserve() again for a new capacity
    void release() {
        lock_guard l(mu);
        if (base) {
            if (device >= 0) {
                int cur;
                cudaGetDevice(&cur);
                cudaSetDevice(device);
                cudaFree(base);
                cudaSetDevice(cur);
            } else if (device == -1) {
                cudaFreeHost(base);
            } else {
                if (host_pinned) {
                    cudaHostUnregister(base);
                    host_pinned = false;
                }
                heap::release(base);
            }
        }

        base = nullptr;
        cap = used = 0;
        parts.clear();
        counts.clear();
    }

    // n bytes, aligned; null when the space is full
    uint8_t* alloc(size_t n, const string& label, size_t align = 256) {
        heap::Scope scope(heap::Arenas);
        lock_guard l(mu);
        if (!align || used > SIZE_MAX - (align - 1))
            return nullptr;

        size_t o = (used + align - 1) / align * align;
        if (o > cap || n > cap - o)
            return nullptr;

        used = o + n;
        parts[label] += n;
        counts[label]++;
        return base + o;
    }
};

struct Spaces {
    vector<unique_ptr<Space>> all;
    mutex mu;

    Space* add(const string& name, int device, size_t cap) {
        lock_guard l(mu);
        all.push_back(make_unique<Space>());
        Space* s = all.back().get();
        s->name = name;
        s->device = device;
        if (cap && !s->reserve(cap)) {
            fprintf(stderr, "cannot reserve %zu MiB for %s\n", cap >> 20, name.c_str());
            exit(1);
        }

        return s;
    }

    // every space with its parts, for the UI
    string json() {
        heap::Scope scope(heap::Diagnostics);
        lock_guard lock(mu);
        string j = "[";
        for (size_t i = 0; i < all.size(); i++) {
            Space& s = *all[i];
            lock_guard l(s.mu);
            char b[256];
            snprintf(b, sizeof(b), "%s{\"name\":\"%s\",\"device\":%d,\"cap\":%zu,\"used\":%zu,\"parts\":[", i ? "," : "", s.name.c_str(),
                     s.device, s.cap, s.used);
            j += b;
            int k = 0;
            for (auto& [label, n] : s.parts) {
                const auto count = s.counts.find(label);
                snprintf(b, sizeof(b), "%s{\"label\":\"%s\",\"bytes\":%zu,\"count\":%zu}", k++ ? "," : "", label.c_str(), n,
                         count == s.counts.end() ? 1 : count->second);
                j += b;
            }

            j += "]}";
        }

        return j + "]";
    }
};
