#pragma once
#include "../src/std.h"
#include "mem.h"
#include "../cuda/launch.h"
#include <algorithm>
#include <unordered_map>

struct GraphMemory {
    Space* space = nullptr;
    size_t captured = 0, bypassed = 0;
    size_t free_at_init = 0;
    bool blocked = false, sealed = false;
    atomic<bool> changed{ false };

    void reset() {
        lock_guard lock(space->mu);
        space->cap = space->used = 0;
        space->parts.clear();
        captured = bypassed = 0;
        blocked = sealed = false;
        changed = true;
    }

    void stop() {
        blocked = true;
        fprintf(stderr, "GPU%d: graph cache is blocked; unavailable shapes use direct launches until graphs are cleared\n", gpu_no(space->device));
    }
};

struct GraphCache {
    GraphMemory* memory = nullptr;
    bool preparing = false;
    struct Kernel {
        cudaKernelNodeParams params;
        vector<uint64_t> data;
        vector<void*> args;
        Kernel(const cudaKernelNodeParams& p, const size_t* sizes, int n) : params(p) {
            size_t words = 0;
            for (int i = 0; i < n; i++)
                words += (sizes[i] + 7) / 8;
            data.resize(words);
            args.reserve(n);
            words = 0;
            for (int i = 0; i < n; i++) {
                args.push_back(data.data() + words);
                memcpy(args.back(), p.kernelParams[i], sizes[i]);
                words += (sizes[i] + 7) / 8;
            }

            params.kernelParams = args.data();
        }

        Kernel(Kernel&&) noexcept = default;
        bool same(const Kernel& b) const {
            const auto& a = params;
            const auto& p = b.params;
            return a.gridDim.x == p.gridDim.x && a.gridDim.y == p.gridDim.y && a.gridDim.z == p.gridDim.z && a.blockDim.x == p.blockDim.x &&
                   a.blockDim.y == p.blockDim.y && a.blockDim.z == p.blockDim.z && a.sharedMemBytes == p.sharedMemBytes && data == b.data;
        }
    };

    struct Family;
    struct Plan {
        vector<Kernel> kernels;
        vector<vector<int>> deps;   // each kernel's predecessors (the one before it, or its branch's: cu_mark)
        Family* family = nullptr;
    };

    // a recording's dependencies: the next kernel's, the fork's, and the ends of the branches since it
    struct Branches {
        Plan* plan;
        vector<int> tail, fork, ends;
        static void kernel(void* c, const cudaKernelNodeParams& p, const size_t* sizes, int n) {
            auto& b = *(Branches*)c;
            b.plan->kernels.emplace_back(p, sizes, n);
            b.plan->deps.push_back(b.tail);
            b.tail = { (int)b.plan->kernels.size() - 1 };
        }
        static void mark(void* c, int m) {
            auto& b = *(Branches*)c;
            if (m == CU_FORK) {
                b.fork = b.tail;
                b.ends.clear();
                return;
            }
            b.ends.insert(b.ends.end(), b.tail.begin(), b.tail.end());
            if (m == CU_BRANCH) {
                b.tail = b.fork;
            } else {
                std::sort(b.ends.begin(), b.ends.end());
                b.ends.erase(std::unique(b.ends.begin(), b.ends.end()), b.ends.end());
                b.tail = b.ends;
            }
        }
    };

    struct Family {
        uint64_t group;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t ex = nullptr;
        vector<cudaGraphNode_t> nodes;
        Plan* current = nullptr;
        bool failed = false;
    };

    unordered_map<uint64_t, Plan> plans;
    vector<unique_ptr<Family>> families;

    bool launch(Plan& p, cudaStream_t st) {
        auto& f = *p.family;
        if (f.failed)
            return false;

        if (f.current != &p) {
            for (size_t i = 0; i < p.kernels.size(); i++) {
                if (p.kernels[i].same(f.current->kernels[i]))
                    continue;

                cudaError_t err = cudaGraphExecKernelNodeSetParams(f.ex, f.nodes[i], &p.kernels[i].params);
                if (err == cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                    f.failed = true;   // some nodes may already have changed; queued launches remain valid
                    memory->stop();
                    return false;
                }

                CK(err);
            }

            f.current = &p;
        }

        if (preparing) {
            cudaError_t err = cudaGraphUpload(f.ex, st);
            if (err == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                f.failed = true;
                memory->stop();
                return false;
            }

            CK(err);
            CK(cudaStreamSynchronize(st));
        } else
            CK(cudaGraphLaunch(f.ex, st));
        return true;
    }

    void clear() {
        for (auto& f : families) {
            CK(cudaGraphExecDestroy(f->ex));
            CK(cudaGraphDestroy(f->graph));
        }

        families.clear();
        plans.clear();
    }

    void run(uint64_t key, cudaStream_t st, const function<void(cudaStream_t)>& f, uint64_t group = UINT64_MAX) {
        heap::Scope scope(heap::Graphs);
        auto direct = [&] {
            if (!preparing) {
                memory->bypassed++;
                f(st);
            }
        };

        auto it = plans.find(key);
        if (it != plans.end()) {
            if (!launch(it->second, st))
                direct();
            return;
        }

        if (memory->blocked || memory->sealed) {
            direct();
            return;
        }

        Plan plan;
        {
            Branches br{ &plan };
            CuLaunchRecorder recorder{ &br, Branches::kernel, Branches::mark };
            cu_recorder = &recorder;
            f(st);
            cu_recorder = nullptr;
        }

        // Sharing stays within one job/wave and one kernel sequence, including format and MTP variants.
        if (group == UINT64_MAX)
            group = key >> 16;
        for (auto& family : families) {
            auto& old = family->current->kernels;
            if (family->group != group || old.size() != plan.kernels.size() || family->current->deps != plan.deps)
                continue;

            bool same = true;
            for (size_t i = 0; i < old.size(); i++)
                same &= old[i].params.func == plan.kernels[i].params.func;
            if (!same)
                continue;

            plan.family = family.get();
            auto& p = plans.emplace(key, std::move(plan)).first->second;
            if (!launch(p, st))
                direct();
            return;
        }

        size_t before, total;
        CK(cudaMemGetInfo(&before, &total));
        if (before < (128u << 20)) {
            memory->stop();
            direct();
            return;
        }

        auto family = make_unique<Family>();
        family->group = group;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t ex = nullptr;
        cudaError_t err;
        {
            err = cudaGraphCreate(&graph, 0);
            vector<cudaGraphNode_t> deps;
            for (size_t i = 0; i < plan.kernels.size(); i++) {
                if (err != cudaSuccess)
                    break;

                deps.clear();
                for (int d : plan.deps[i])
                    deps.push_back(family->nodes[d]);
                cudaGraphNode_t node;
                err = cudaGraphAddKernelNode(&node, graph, deps.data(), deps.size(), &plan.kernels[i].params);
                if (err == cudaSuccess)
                    family->nodes.push_back(node);
            }
        }
#if CUDART_VERSION >= 12000
        if (err == cudaSuccess)
            err = cudaGraphInstantiate(&ex, graph, 0);
#else
        if (err == cudaSuccess)
            err = cudaGraphInstantiate(&ex, graph, nullptr, nullptr, 0);
#endif
        if (err == cudaSuccess)
            err = cudaGraphUpload(ex, st);
        if (err == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            if (graph)
                CK(cudaGraphDestroy(graph));
            if (ex)
                CK(cudaGraphExecDestroy(ex));
            memory->stop();
            direct();
            return;
        }

        CK(err);
        family->ex = ex;
        family->graph = graph;
        plan.family = family.get();
        family->current = &plans.emplace(key, std::move(plan)).first->second;
        families.push_back(std::move(family));
        memory->captured++;
        size_t after;
        CK(cudaMemGetInfo(&after, &total));
        if (before > after) {
            auto* s = memory->space;
            lock_guard lock(s->mu);
            s->cap = s->used += before - after;
            s->parts["observed graph/driver growth"] = s->used;
            memory->changed = true;
        }

        if (preparing)
            CK(cudaStreamSynchronize(st));
        else
            CK(cudaGraphLaunch(ex, st));
    }
};
