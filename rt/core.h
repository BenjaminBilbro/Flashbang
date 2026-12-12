#pragma once
// Flashbang runtime core: clock, telemetry, jobs, steps, lanes, dependency edges (RUNTIME.md 3-4)
#include "../src/std.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "heap.h"
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

inline uint64_t now_ns() {
#ifdef _WIN32
    static const double k = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return 1e9 / (double)f.QuadPart;
    }();

    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (uint64_t)(c.QuadPart * k);
#else
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

// the GPUs' numbers (nvidia-smi's) by CUDA device, whose order is the pipeline's (head_gpu last): what people read has these
inline vector<int> g_gpus;
inline int gpu_no(int d) { return d < (int)g_gpus.size() ? g_gpus[d] : d; }
inline string gpu_name(int d) { return "GPU" + to_string(gpu_no(d)); }

// what a job does (telemetry and the UI show it)
enum Kind : uint8_t {
    K_EMBED,
    K_NGRAM,
    K_ENGRAM,
    K_GDN,
    K_QSA,
    K_ROUTE,
    K_EXPERTS,
    K_COMBINE,
    K_HEAD,
    K_COPY,
    K_LOAD,
    K_PLAN,
    K_STEP,
    K_VISION,
    K_MTP,
    K_KVOUT,   // KV snapshots and parks: copies out of VRAM, file writes
    K_KVIN,    // copies into VRAM, file reads
    K_ITEXT,   // an image: its prompt through the text encoder, the denoising steps, the decoder
    K_DENOISE,
    K_DECODE,
    K_COUNT
};
inline const char* kKindNames[K_COUNT] = { "embed",   "ngram", "engram", "gdn",  "qsa",  "route",  "experts",
                                           "combine", "head",  "copy",   "load", "plan", "step", "vision", "mtp", "kv store", "kv load",
                                           "image text", "denoise", "image decode" };

// what a copy job moves (telemetry: a span's flags >> 8; the UI labels copies with these)
enum Copy : uint8_t {
    C_NONE,
    C_META,       // a step's metadata
    C_EMBED,      // its embeddings into the first stage
    C_NGRAM,      // the n-gram rows
    C_RESIDUAL,   // the residual from one GPU's layers to the next GPU's (with its 16-bit pack and unpack)
    C_ROUTING,    // routing to the host (upload policy)
    C_TO_CPU,     // routing and input rows for the CPU experts
    C_XIN,        // expert weights into GPU slots (load, promotions, uploads)
    C_XOUT,       // expert weights out of GPU slots back to DRAM
    C_WEIGHTS,    // dense weights (load)
    C_LOGITS,
    C_MTP,        // the MTP pass's metadata, rows and embeddings
    C_DRAFTS,
    C_COUNT
};
inline const char* kCopyNames[C_COUNT] = { "copy",       "metadata", "embeddings", "n-gram rows", "residual", "routing",
                                           "to CPU",     "experts in", "experts out", "weights",  "logits",   "MTP rows",
                                           "drafts" };

// telemetry span, also the wire format (32 bytes)
struct Ev {
    uint64_t t0, t1;   // start, end (ns)
    uint32_t step;     // its step's id
    uint32_t aux;      // bytes (copies), tokens (steps), the work item (CPU lanes)
    uint16_t row;      // its telemetry row (a lane's stream or worker, a wave, the conductor)
    uint8_t kind;      // Kind
    uint8_t wave;
    int16_t layer;    // -1: none
    uint16_t flags;   // 1: a step's span, 2: a step's span opening; a copy's Copy << 8
};
static_assert(sizeof(Ev) == 32);

struct Telemetry {
    mutex mu;
    vector<Ev> evs;
    vector<pair<string, string>> rows;   // (name, group)
    int xrow = -1;                       // QFN: the experts' rows, CPU misses then promotions (zero-length marks, aux a count)

    int add_row(const string& name, const string& group) {
        lock_guard l(mu);
        rows.push_back({ name, group });
        return (int)rows.size() - 1;
    }

    void emit(const Ev& e) {
        heap::Scope scope(heap::Telemetry);
        lock_guard l(mu);
        evs.push_back(e);
    }

    // the spans so far into out (swapped, so no copy), the buffer cleared
    void drain(vector<Ev>& out) {
        lock_guard l(mu);
        out.swap(evs);
        evs.clear();
    }
};
inline Telemetry g_tel;

struct Lane;
struct Step;

// a unit of work on one lane: GPU work enqueued on a stream, or CPU work of `items` work items
struct Job {
    Kind kind = K_COPY;
    uint8_t wave = 0;
    int16_t layer = -1;
    Lane* lane = nullptr;
    int stream = 0;                    // GPU lanes: 0 compute, 1 h2d, 2 d2h
    atomic<int> wait{ 0 };             // dependencies not yet satisfied
    vector<Job*> deps;                 // the jobs it depends on
    vector<Job*> on_launch, on_done;   // the jobs released when it is launched / done
    int items = 1;                     // CPU lanes: work items
    atomic<int> next_item{ 0 };        // CPU lanes: the next item to take
    atomic<int> done_items{ 0 };
    function<void(Job&, int)> cpu;     // CPU lanes: runs one work item
    function<void(Job&)> prep;         // CPU lanes: runs once on release, may set items from data
    function<void(Job&, void*)> gpu;   // GPU lanes: enqueue on the given cudaStream_t
    uint32_t aux = 0;                  // telemetry: bytes copied
    uint8_t what = C_NONE;             // telemetry: what a copy moves
    uint8_t hold = 0;                  // GPU lanes with drafts_first: 1: no later step's compute job launches before its step's job of 2
    Step* st = nullptr;                // its step
    void* ev[2] = {};                  // GPU lanes: ev[1] the end cudaEvent_t (ev[0] unused)

    // telemetry (ns): dependencies satisfied, started, done
    uint64_t t_ready = 0;
    uint64_t t_start = 0;
    uint64_t t_end = 0;
};

// one wave's step (or a load): its jobs, done when every job is
struct Step {
    uint32_t id = 0;
    int wave = 0;                  // -1: not a wave's step (a load)
    int tokens = 0;                // tokens
    int prefill = 0;               // of which prompt tokens
    int64_t result = -1;           // the tokens it samples
    uint64_t t0 = 0;               // planned (ns)
    vector<unique_ptr<Job>> jobs;
    atomic<int> left{ 0 };         // jobs not done
    atomic<bool> past0{ false };   // its stage-0 work is done (the conductor starts the next wave then)
    atomic<int> cpu_rows{ 0 };     // routings its CPU experts compute, over the layers (QFN)
    uint64_t mtp_t0 = 0, mtp_ns = 0;   // DSpark's draft pass: its start, its time (sampled to drafts, ns)
};

struct Lane {
    int id = 0;
    int device = -1;   // >= 0: a GPU lane
    string name;
    virtual void push(Job* j) = 0;   // a job whose dependencies are satisfied
    virtual ~Lane() = default;
};

// conductor inbox: finished steps
struct Inbox {
    mutex mu;
    condition_variable cv;
    deque<Step*> done;
    bool poke = false;   // wake the conductor without a step (requests, settings, stage 0 left)

    void post(Step* s) {
        {
            lock_guard l(mu);
            done.push_back(s);
        }

        cv.notify_one();
    }

    void wake() {
        {
            lock_guard l(mu);
            poke = true;
        }

        cv.notify_one();
    }
};
inline Inbox g_inbox;

// a dependency of j satisfied: ready to run when it was the last
inline void release(Job* j) {
    if (j->wait.fetch_sub(1) == 1) {
        j->t_ready = now_ns();
        j->lane->push(j);
    }
}

inline void launched(Job* j) {
    for (Job* d : j->on_launch)
        release(d);
}

inline void complete(Job* j) {
    for (Job* d : j->on_done)
        release(d);
    if (j->st->left.fetch_sub(1) == 1)
        g_inbox.post(j->st);
}

// b after a. On the same GPU: satisfied when a is launched (stream order / event wait); otherwise when a completes
inline void edge(Job* a, Job* b) {
    b->wait++;
    b->deps.push_back(a);
    (a->lane->device >= 0 && a->lane == b->lane ? a->on_launch : a->on_done).push_back(b);
}

inline Job* add_job(Step* s, Lane* lane, Kind kind, int layer, int stream = 0) {
    heap::Scope scope(heap::Scheduler);
    s->jobs.push_back(make_unique<Job>());
    Job* j = s->jobs.back().get();
    j->kind = kind;
    j->lane = lane;
    j->layer = (int16_t)layer;
    j->stream = stream;
    j->wave = (uint8_t)s->wave;
    j->st = s;
    return j;
}

// the step's jobs without dependencies to their lanes
inline void submit(Step* s) {
    s->left = (int)s->jobs.size();
    vector<Job*> roots;
    for (auto& j : s->jobs)
        if (j->wait == 0)
            roots.push_back(j.get());
    for (Job* j : roots) {
        j->t_ready = now_ns();
        j->lane->push(j);
    }
}
