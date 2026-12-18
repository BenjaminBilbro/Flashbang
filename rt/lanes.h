#pragma once
// Execution lanes: a CPU worker pool, and one driver thread per GPU (RUNTIME.md 4)
#include "../src/std.h"
#include "core.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <fstream>
#include <functional>
#include <memory>
#include <nvtx3/nvToolsExt.h>   // header-only; ranges and thread names show in Nsight Systems, no cost otherwise
#ifdef _WIN32
#include <intrin.h>
#endif
#ifndef _WIN32
#include <pthread.h>
#include <sched.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

using CpuList = vector<pair<int, int>>;   // logical CPUs: {processor group, number}

// the logical CPUs the pinned CPU workers leave free (their hyperthread siblings, CPU 0), set at startup: the other
// engine threads (GPU lanes, conductor, IO) run there, off the workers' CPUs. name_thread moves each thread there; a
// worker then pins itself to its own
inline CpuList g_free_cpus;

// the calling thread on the CPUs of s (on Windows those in the processor group of s[0])
inline void pin_set(const CpuList& s) {
#ifdef _WIN32
    GROUP_AFFINITY g{};
    g.Group = (WORD)s[0].first;
    for (auto c : s)
        if (c.first == s[0].first)
            g.Mask |= (KAFFINITY)1 << c.second;
    SetThreadGroupAffinity(GetCurrentThread(), &g, nullptr);
#else
    cpu_set_t cs;
    CPU_ZERO(&cs);
    for (auto c : s)
        CPU_SET(c.second, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
#endif
}

// the calling thread named (for Nsight Systems) and moved to the free CPUs
inline void name_thread(const string& n) {
    if (!g_free_cpus.empty())
        pin_set(g_free_cpus);
#ifdef _WIN32
    nvtxNameOsThreadA(GetCurrentThreadId(), n.c_str());
#else
    nvtxNameOsThreadA((uint32_t)syscall(SYS_gettid), n.c_str());
#endif
}

// one logical CPU per physical core, the core's last hyperthread: the hyperthread siblings stay free for
// the GPU lanes, the conductor and the OS
inline CpuList core_cpus() {
    CpuList r;
#ifdef _WIN32
    DWORD n = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &n);
    vector<uint8_t> b(n);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)b.data(), &n))
        return r;

    for (DWORD o = 0; o < n;) {
        auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(b.data() + o);
        const GROUP_AFFINITY& g = p->Processor.GroupMask[0];
        for (int i = 63; i >= 0; i--) {
            if (g.Mask >> i & 1) {
                r.push_back({ g.Group, i });
                break;
            }
        }

        o += p->Size;
    }
#else
    cpu_set_t cs;
    sched_getaffinity(0, sizeof cs, &cs);
    vector<bool> seen(CPU_SETSIZE);
    for (int c = 0; c < CPU_SETSIZE; c++) {
        if (!CPU_ISSET(c, &cs) || seen[c])
            continue;

        std::ifstream f("/sys/devices/system/cpu/cpu" + to_string(c) + "/topology/thread_siblings_list");
        string s;
        std::getline(f, s);
        int last = c;
        for (size_t i = 0; i < s.size();) {   // "0,36" or "0-1"
            const int a = atoi(s.c_str() + i);
            size_t j = s.find_first_of(",-", i);
            int b = a;
            if (j != string::npos && s[j] == '-') {
                b = atoi(s.c_str() + j + 1);
                j = s.find(',', j);
            }

            for (int k = a; k <= b && k < CPU_SETSIZE; k++) {
                seen[k] = true;
                if (CPU_ISSET(k, &cs))
                    last = std::max(last, k);
            }

            if (j == string::npos)
                break;

            i = j + 1;
        }

        r.push_back({ 0, last });
    }
#endif
    std::sort(r.begin(), r.end());
    return r;
}

// every logical CPU this process may use but those in `taken`
inline CpuList free_cpus(const CpuList& taken) {
    CpuList r;
#ifdef _WIN32
    DWORD n = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &n);
    vector<uint8_t> b(n);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)b.data(), &n))
        return r;

    for (DWORD o = 0; o < n;) {
        auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(b.data() + o);
        const GROUP_AFFINITY& g = p->Processor.GroupMask[0];
        for (int i = 0; i < 64; i++)
            if (g.Mask >> i & 1)
                r.push_back({ g.Group, i });
        o += p->Size;
    }
#else
    cpu_set_t cs;
    sched_getaffinity(0, sizeof cs, &cs);
    for (int c = 0; c < CPU_SETSIZE; c++)
        if (CPU_ISSET(c, &cs))
            r.push_back({ 0, c });
#endif
    std::erase_if(r, [&](auto c) { return std::find(taken.begin(), taken.end(), c) != taken.end(); });
    std::sort(r.begin(), r.end());
    return r;
}

// CPU domains for the expert shards: logical CPUs grouped by NUMA node ("numa"), by L3 cache ("l3", e.g. a Ryzen's
// CCDs, which share one memory controller but not their L3), or all one ("one": empty)
inline vector<CpuList> cpu_domains(const string& kind) {
    vector<CpuList> r;
    if (kind == "one")
        return r;
#ifdef _WIN32
    const LOGICAL_PROCESSOR_RELATIONSHIP rel = kind == "l3" ? RelationCache : RelationNumaNode;
    DWORD n = 0;
    GetLogicalProcessorInformationEx(rel, nullptr, &n);
    vector<uint8_t> b(n);
    if (!GetLogicalProcessorInformationEx(rel, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)b.data(), &n))
        return r;

    for (DWORD o = 0; o < n;) {
        auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(b.data() + o);
        o += p->Size;
        if (rel == RelationCache && p->Cache.Level != 3)
            continue;

        const GROUP_AFFINITY& g = rel == RelationCache ? p->Cache.GroupMask : p->NumaNode.GroupMask;
        CpuList d;
        for (int i = 0; i < 64; i++)
            if (g.Mask >> i & 1)
                d.push_back({ g.Group, i });
        if (!d.empty())
            r.push_back(d);
    }
#else
    auto parse = [](const string& s) {   // "0-5,12-17"
        vector<int> v;
        for (size_t i = 0; i < s.size();) {
            const int a = atoi(s.c_str() + i);
            size_t j = s.find_first_of(",-", i);
            int b = a;
            if (j != string::npos && s[j] == '-') {
                b = atoi(s.c_str() + j + 1);
                j = s.find(',', j);
            }

            for (int k = a; k <= b; k++)
                v.push_back(k);
            if (j == string::npos)
                break;

            i = j + 1;
        }

        return v;
    };

    vector<string> seen;
    for (int c = 0; c < CPU_SETSIZE; c++) {
        std::ifstream f(kind == "l3" ? "/sys/devices/system/cpu/cpu" + to_string(c) + "/cache/index3/shared_cpu_list"
                                     : "/sys/devices/system/node/node" + to_string(c) + "/cpulist");
        string s;
        if (!std::getline(f, s)) {
            if (kind == "l3")
                continue;

            break;
        }

        if (std::find(seen.begin(), seen.end(), s) != seen.end())
            continue;

        seen.push_back(s);
        CpuList d;
        for (int k : parse(s))
            d.push_back({ 0, k });
        if (!d.empty())
            r.push_back(d);
    }
#endif
    return r;
}

// the calling thread on CPU c alone
inline void pin_thread(pair<int, int> c) {
#ifdef _WIN32
    GROUP_AFFINITY g{};
    g.Group = (WORD)c.first;
    g.Mask = (KAFFINITY)1 << c.second;
    SetThreadGroupAffinity(GetCurrentThread(), &g, nullptr);
#else
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(c.second, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
#endif
}

// n threads running f(i), pinned round robin to cpus (empty: not pinned); background: at low CPU and IO priority
inline vector<thread> spawn(int n, CpuList cpus, bool background, function<void(int)> f) {
    vector<thread> t;
    for (int i = 0; i < n; i++) {
        t.emplace_back([=] {
            if (!cpus.empty())
                pin_thread(cpus[i % cpus.size()]);
#ifdef _WIN32
            if (background)
                SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
#else
            if (background)
                setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 10);
#endif
            f(i);
        });
    }

    return t;
}

// a CUDA call that must succeed
#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        cudaError_t e_ = (x);                                                                                                              \
        if (e_ != cudaSuccess) {                                                                                                           \
            fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);                                             \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)

// A pool of workers over queues. Worker w serves the queues serve[w] (its CPU domain's, then the shared one), taking
// work items from the oldest ready job among them, and when they are empty helps with steal[w] (the other domains');
// whoever finishes a job's last item completes it. A CpuLane is one queue of a pool; the IO lane has a pool of its own.
// Each queue has two classes: prompt work (jobs of steps with prompt tokens) goes only when no other work is ready, and
// only to the last lo_cap workers, so a prompt's hundreds of CPU experts a layer neither hold up decoding steps nor
// stream through every core's caches (workers are pinned in core order: the last ones share the last L3)
struct CpuPool {
    struct Item {   // a queued job, with its push order
        uint64_t seq;
        Job* j;
    };

    mutex mu;
    condition_variable cv;
    vector<deque<Item>> q[2];    // the queues: [0] everything else, [1] prompt work
    vector<vector<int>> serve;   // per worker: the queues it takes from
    vector<vector<int>> steal;   // per worker: the queues it helps with
    CpuList pin;                 // per worker: its CPU (empty: not pinned)
    vector<string> wname;        // per worker: its name (and telemetry row)
    vector<thread> th;
    uint64_t seq = 0;          // pushes so far
    atomic<int> qitems{ 0 };   // queued work items (fast check for short spin before kernel sleep)
    int lo_cap = INT_MAX;      // the last workers that may run prompt work
    int row0 = 0;              // the first worker's telemetry row
    bool quit = false;

    void cap(int n) {   // n <= 0: every worker
        {
            lock_guard l(mu);
            lo_cap = n > 0 ? n : INT_MAX;
        }

        cv.notify_all();
    }

    void start(int nq, const string& group) {
        q[0].resize(nq);
        q[1].resize(nq);
        for (size_t w = 0; w < serve.size(); w++) {
            const int r = g_tel.add_row(wname[w], group);
            if (!w)
                row0 = r;
        }

        for (size_t w = 0; w < serve.size(); w++)
            th.emplace_back([this, w] { loop((int)w); });
    }

    void push(int k, Job* j) {
        {
            lock_guard l(mu);
            q[j->st && j->st->prefill > 0][k].push_back({ seq++, j });
            qitems.fetch_add(j->items, std::memory_order_release);
        }

        cv.notify_all();
    }

    // the queue of the oldest job of class c in worker w's queues, else in those it helps with (-1: none)
    int pick(int w, int c) {
        int k = -1;
        for (auto* s : { &serve[w], &steal[w] }) {
            for (int x : *s)
                if (!q[c][x].empty() && (k < 0 || q[c][x].front().seq < q[c][k].front().seq))
                    k = x;
            if (k >= 0)
                break;
        }

        return k;
    }

    void loop(int w) {
        heap::Scope scope(heap::CpuScratch);
        name_thread(wname[w]);
        if (!pin.empty())
            pin_thread(pin[w]);
        const bool spin_ok = !pin.empty();
        for (;;) {
            // the next item of the oldest job of the first class with work (prompt work on the last lo_cap workers)
            Job* j;
            int item;
            if (spin_ok && qitems.load(std::memory_order_acquire) <= 0 && !quit) {
                const uint64_t t0 = now_ns();
                while (qitems.load(std::memory_order_acquire) <= 0 && !quit && now_ns() - t0 < 80000ull) {
#if defined(_WIN32) && (defined(_M_X64) || defined(_M_IX86))
                    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#endif
                }
            }
            {
                unique_lock l(mu);
                int k = -1, c = 0;
                cv.wait(l, [&] {
                    k = pick(w, c = 0);
                    if (k < 0 && w >= (int)serve.size() - lo_cap)
                        k = pick(w, c = 1);
                    return quit || k >= 0;
                });

                if (quit)
                    return;

                j = q[c][k].front().j;
                item = j->next_item++;
                qitems.fetch_sub(1, std::memory_order_relaxed);
                if (item + 1 >= j->items)
                    q[c][k].pop_front();
            }

            uint64_t t0 = now_ns();
            if (item == 0)
                j->t_start = t0;
            nvtxRangePushA(kKindNames[j->kind]);
            j->cpu(*j, item);
            nvtxRangePop();
            uint64_t t1 = now_ns();
            g_tel.emit({ t0, t1, j->st->id, (uint32_t)item, (uint16_t)(row0 + w), j->kind, j->wave, j->layer, 0 });
            if (j->done_items.fetch_add(1) + 1 == j->items) {
                j->t_end = t1;
                complete(j);
            }
        }
    }
};

struct CpuLane : Lane {
    CpuPool* pool = nullptr;
    int qi = 0;                // its queue in the pool
    int workers = 0;           // the workers that serve it
    unique_ptr<CpuPool> own;   // a pool of its own

    CpuLane(int id_, const string& nm, CpuPool* p, int k, int nw) : pool(p), qi(k), workers(nw) {
        id = id_;
        name = nm;
    }

    // with a pool of its own, not pinned
    CpuLane(int id_, const string& nm, int nw) : workers(nw), own(new CpuPool) {
        id = id_;
        name = nm;
        pool = own.get();
        for (int w = 0; w < nw; w++) {
            pool->serve.push_back({ 0 });
            pool->steal.push_back({});
            pool->wname.push_back(nm + " w" + to_string(w));
        }

        pool->start(1, nm);
    }

    void push(Job* j) override {
        if (j->prep)
            j->prep(*j);
        if (j->items <= 0) {
            j->t_start = j->t_end = now_ns();
            complete(j);
            return;
        }

        pool->push(qi, j);
    }
};

// One thread owns the device: launches ready jobs on its compute / h2d / d2h streams, polls their end events.
// Compute is the thread's per-thread default stream, where the fbcu kernels launch (fbcu built with
// --default-stream per-thread). Event times map to the host clock through a periodically recorded reference.
struct GpuLane : Lane {
    thread th;
    mutex mu;
    condition_variable cv;
    deque<Job*> q;                 // ready jobs
    deque<Job*> fl[3];             // per stream: launched jobs, not seen finished yet
    uint64_t last_end[3] = {};     // per stream: the end of the last job seen finished
    double pace[3] = {};           // per stream: the fastest large copy's ns a byte (0: none seen)
    cudaStream_t s[3] = {};        // compute, h2d, d2h
    cudaStream_t scal = nullptr;   // the clock reference's stream
    mutex pmu;                     // guards pool
    vector<cudaEvent_t> pool;      // spare events
    atomic<size_t> event_count{ 0 };
    cudaEvent_t ref = nullptr;   // the clock reference: recorded at host time ref_ns
    uint64_t ref_ns = 0;
    int row0 = 0;   // the compute stream's telemetry row (h2d, d2h follow)
    atomic<int> prompt_cap{ 0 };   // prompt work's compute jobs in flight at most (0: any; prefill_kernels while some stream decodes)
    int prompt_runs = 0;           // prompt work's compute jobs launched and not finished
    // an image model's kernels (RUNTIME.md 2.8): alone three are in flight; beside the language model's (shared) they get image_share
    // percent of the time, at most 10 ms of it saved up
    atomic<int> image_share{ 25 };
    atomic<bool> shared{ false };
    int image_runs = 0;        // launched and not finished
    double image_ns = 0;       // the time they have (ns), counted until image_t
    uint64_t image_t = 0;
    double image_piece = 1e6;  // about what one takes
    atomic<bool> drafts_first{ false };   // a step's draft pass goes before later steps' layers, which wait while it samples
    Step* held = nullptr;                 // the step they wait for
    atomic<bool> ready{ false };
    function<void(GpuLane&)> init;   // runs on the lane thread at startup

    // with work in flight and nothing done: yields for poll_spin_us, then naps of 1, 2, 4 .. us up to poll_max_us
    // (0: yield only, a spinning core). A push ends a nap. Windows: any nap under 0.5 ms takes about 28 us (a request
    // of <= 4 us; from 5 us on it can take a whole 0.5 ms timer tick).
    atomic<int> poll_max_us{ 4 }, poll_spin_us{ 5000 };
    atomic<bool> napping{ false };
    uint64_t naps = 0;
#ifdef _WIN32
    HANDLE nap_timer = nullptr, nap_wake = nullptr;
#endif

    GpuLane(int id_, int dev, function<void(GpuLane&)> init_fn) : init(std::move(init_fn)) {
        id = id_;
        device = dev;
        name = gpu_name(dev);
        row0 = g_tel.add_row(name + " compute", name);
        g_tel.add_row(name + " h2d", name);
        g_tel.add_row(name + " d2h", name);
        th = thread([this] { run(); });
        while (!ready)
            std::this_thread::yield();
    }

    void push(Job* j) override {
        {
            lock_guard l(mu);
            q.push_back(j);
        }

        cv.notify_one();
#ifdef _WIN32
        if (napping.load())
            SetEvent(nap_wake);
#endif
    }

    void nap(int us) {
        naps++;
#ifdef _WIN32
        napping = true;
        bool empty;
        {
            lock_guard l(mu);
            empty = q.empty();
        }

        if (empty) {
            LARGE_INTEGER d;
            d.QuadPart = -10LL * (us >= 500 ? us : std::min(us, 4));
            SetWaitableTimer(nap_timer, &d, 0, nullptr, nullptr, FALSE);
            HANDLE h[2] = { nap_wake, nap_timer };
            WaitForMultipleObjects(2, h, FALSE, INFINITE);
        }

        napping = false;
#else
        unique_lock l(mu);
        cv.wait_for(l, std::chrono::microseconds(us), [&] { return !q.empty(); });
#endif
    }

    void reserve_events(size_t n) {
        lock_guard l(pmu);
        while (pool.size() < n) {
            cudaEvent_t e;
            CK(cudaEventCreate(&e));
            CK(cudaEventRecord(e, s[0]));
            pool.push_back(e);
            event_count++;
        }

        CK(cudaStreamSynchronize(s[0]));
    }

    cudaEvent_t take() {
        lock_guard l(pmu);
        if (pool.empty()) {
            cudaEvent_t e;
            CK(cudaEventCreate(&e));
            event_count++;
            return e;
        }

        cudaEvent_t e = pool.back();
        pool.pop_back();
        return e;
    }

    // a step's events go back once the whole step is done: no dependent can still wait on them
    void retire(Job* j) {
        lock_guard l(pmu);
        for (void* e : j->ev)
            if (e)
                pool.push_back((cudaEvent_t)e);
    }

    void calibrate() {
        CK(cudaEventRecord(ref, scal));
        CK(cudaEventSynchronize(ref));
        ref_ns = now_ns();
    }

    void run() {
        heap::Scope scope(heap::Scheduler);
        CK(cudaSetDevice(device));
        name_thread(name + " lane");
        s[0] = cudaStreamPerThread;
        CK(cudaStreamCreateWithFlags(&s[1], cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&s[2], cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&scal, cudaStreamNonBlocking));
        CK(cudaEventCreate(&ref));
#ifdef _WIN32
        nap_timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        nap_wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
#else
        prctl(PR_SET_TIMERSLACK, 1000);   // 1 us: naps end on time
#endif
        calibrate();
        if (init)
            init(*this);
        ready = true;

        bool inflight = false;
        int misses = 0;
        uint64_t t_idle = 0;   // when the current run of empty polls began
        auto poll = [&] {      // finishes the jobs whose end event passed; true if any
            bool any = false;
            inflight = false;
            for (int k = 0; k < 3; k++) {
                while (!fl[k].empty() && cudaEventQuery((cudaEvent_t)fl[k].front()->ev[1]) == cudaSuccess) {   // in stream order
                    finish(k);
                    fl[k].pop_front();
                    any = true;
                }

                inflight |= !fl[k].empty();
            }

            return any;
        };

        for (;;) {
            // launch the ready jobs; completions are polled between launches, so CPU legs start as soon as their
            // inputs land
            bool busy = false;
            for (;;) {
                // the oldest step first (FIFO within a step): waves that start together then drift apart into a
                // pipeline over the stages instead of moving through them as a convoy. Prompt work (steps with prompt
                // tokens, as in the CPU pool) keeps at most prompt_cap compute jobs in flight, so a decoding step's
                // next kernel waits behind that many of a prompt's kernels rather than its queued layers. While a step
                // samples for its draft pass (held), later steps' layers wait: launched, they would all run before it.
                // An image's kernel goes first when it is due, else not at all
                Job* j = nullptr;
                {
                    lock_guard l(mu);
                    const int cap = prompt_cap.load(std::memory_order_relaxed);
                    const bool hold = cap > 0 && prompt_runs >= cap;
                    auto it = q.end(), im = q.end();
                    for (auto i = q.begin(); i != q.end(); ++i) {
                        if (image(*i)) {
                            if (im == q.end())
                                im = i;
                            continue;
                        }

                        const bool wait = (*i)->stream == 0 && ((hold && prompt(*i)) || (held && (*i)->st->id > held->id));
                        if (!wait && (it == q.end() || (*i)->st->id < (*it)->st->id))
                            it = i;
                    }

                    if (im != q.end() && !held && image_due())
                        it = im;
                    if (it != q.end()) {
                        j = *it;
                        q.erase(it);
                    }
                }

                if (!j)
                    break;

                nvtxRangePushA(kKindNames[j->kind]);
                launch(j);
                nvtxRangePop();
                poll();
                busy = true;
            }

            busy |= poll();
            if (!inflight && now_ns() - ref_ns > 2000000000ull)
                calibrate();
            if (busy) {
                misses = 0;
                continue;
            }

            // nothing happened: spin, nap, or (nothing in flight) wait for a push
            const int mx = poll_max_us.load();
            if (inflight) {
                if (!misses++)
                    t_idle = now_ns();
                if (mx <= 0 || now_ns() - t_idle < (uint64_t)poll_spin_us.load() * 1000) {
                    std::this_thread::yield();
                    misses = 1;
                } else {
                    nap(std::min(mx, 1 << std::clamp(misses - 2, 0, 12)));
                }
            } else {
                misses = 0;
                unique_lock l(mu);
                cv.wait_for(l, std::chrono::milliseconds(2), [&] { return !q.empty(); });
            }
        }
    }

    void launch(Job* j) {
        const int k = j->stream;
        cudaStream_t st = s[k];
        for (Job* p : j->deps)
            if (p->lane == this && p->stream != k)
                CK(cudaStreamWaitEvent(st, (cudaEvent_t)p->ev[1], 0));
        // every job records an end event, so its span ends when the GPU finished it (bench throughput at 1 and 16
        // streams is the same within noise as with events only where the host or another stream needs one)
        j->ev[1] = take();
        prompt_runs += prompt(j) && k == 0;
        image_runs += image(j);
        if (j->hold)
            held = j->hold == 1 && drafts_first ? j->st : nullptr;
        j->t_start = now_ns();   // its submission; finish infers the start
        j->gpu(*j, st);
        CK(cudaEventRecord((cudaEvent_t)j->ev[1], st));
#ifdef _WIN32
        if (k == 1 || (k == 0 && j->kind == K_EXPERTS && prompt(j)))
            cudaStreamQuery(st);   // flush WDDM queue so cross-stream cudaStreamWaitEvent wakes without batching stalls
#endif
        fl[k].push_back(j);
        launched(j);
    }

    uint64_t event_ns(void* e) {
        float b;
        CK(cudaEventElapsedTime(&b, ref, (cudaEvent_t)e));
        return ref_ns + (int64_t)(b * 1e6);
    }

    // stream k's first job, its end event passed. It started at its submission, the previous job's end on the stream,
    // or its other-stream deps' ends, whichever came last
    void finish(int k) {
        Job* j = fl[k].front();
        uint64_t t0 = std::max(j->t_start, last_end[k]);
        for (Job* p : j->deps)
            if (p->lane == this && p->stream != k)
                t0 = std::max(t0, event_ns(p->ev[1]));
        j->t_end = event_ns(j->ev[1]);
        j->t_start = std::min(t0, j->t_end);
        last_end[k] = j->t_end;

        // a handoff between GPUs can wait in the driver behind the kernels launched before it: its start is its end less
        // what its size takes, 20 us and the pace of the fastest one or weight upload (an event ahead of it would tell,
        // but makes the small copies wait too)
        if (k && j->aux >= 1 << 20 && (j->what == C_RESIDUAL || j->what == C_WEIGHTS)) {
            const double p = (double)(j->t_end - j->t_start) / j->aux;
            if (p > 1.0 / 64 && (!pace[k] || p < pace[k]))   // (no link moves 64 GB/s)
                pace[k] = p;
        }
        if (k && j->what == C_RESIDUAL && pace[k])
            j->t_start = std::max(j->t_start, j->t_end - (uint64_t)(20000 + j->aux * pace[k]));

        prompt_runs -= prompt(j) && k == 0;
        if (image(j)) {
            const double ns = (double)(j->t_end - j->t_start);
            image_runs--;
            image_ns -= ns;
            image_piece += (ns - image_piece) / 16;
        }

        g_tel.emit({ j->t_start, j->t_end, j->st->id, j->aux, (uint16_t)(row0 + k), j->kind, j->wave, j->layer, (uint16_t)(j->what << 8) });
        complete(j);
    }

    static bool prompt(const Job* j) { return j->st && j->st->prefill > 0; }
    static bool image(const Job* j) { return j->stream == 0 && j->kind >= K_ITEXT && j->kind <= K_DECODE; }

    bool image_due() {
        const uint64_t t = now_ns();
        if (!shared) {
            image_ns = 0;
            image_t = t;
            return image_runs < 3;
        }

        image_ns = std::min(1e7, image_ns + (t - image_t) * (image_share / 100.0));
        image_t = t;
        return image_ns > image_runs * image_piece;
    }
};
