#pragma once
// GPU expert cache (RUNTIME.md 6.3). Per layer a slab of slots on the GPU that runs the layer; a slot is one expert
// bundle [gate rows | up rows | down rows | 16 B pad] (gate and up share a format in every layer). Residency is
// chosen at startup from routing counts, hottest first over each GPU's layers. Experts without a gate (M5N's squared
// ReLU) have bundles [up rows | down rows | pad]. Misses either compute on the CPU
// or exchange bundles with DRAM and run on the GPU. File reads use IO workers. The DRAM caches partition experts by
// CPU domain (e mod domains); preload first-touches them on that domain. Counts are saved back while serving.
// Full preload (expert_preload_all) replaces the DRAM caches with one immutable copy of every expert.
// Shaped at compile time by its model's layers, experts, expert FFN width and model width (ExpertCache: Qwen3.8 Flash Next's).
#include "../src/std.h"
#include "tcache.h"
#include "ops.h"
#include "../model/qwen-3.8-flash-next.h"
#include <fstream>

constexpr uint32_t FBXS_MAGIC = 0x53584246;   // "FBXS": the routing stats file

// what the stats read, the same for every shape
struct ExpertCounts {
    atomic<uint64_t> n_hit{ 0 };    // routings since the last stats report: resident
    atomic<uint64_t> n_all{ 0 };    // and all
    atomic<uint64_t> n_miss{ 0 };   // experts computed on the CPU so far (per step and layer)
    atomic<uint64_t> n_promo{ 0 };  // promotions so far
    atomic<uint64_t> n_promo_read{ 0 };   // of them read from the files (not in a DRAM cache)
    vector<unique_ptr<fio::BlobLru>> dram;   // per CPU domain: bundles [gate rows | up rows | down rows]

    atomic<bool> tail{ false };     // tail_skip

    // tail_skip: the misses (rows by expert) that no token has above the lightest 3 in 10 of its K experts (ids, pos, weights
    // of the T tokens) dropped; true if none is left, whose sum is zero
    bool skip_tail(vector<vector<pair<int, float>>>& rows, const int* ids, const int* pos, const float* wts, int T, int K) {
        const int keep = K - (3 * K + 5) / 10;
        vector<char> top(rows.size());
        for (int i = 0; i < T * K; i++) {
            if (pos[i] >= 0)
                continue;

            const float* w = wts + i / K * K;
            top[ids[i]] |= std::count_if(w, w + K, [&](float x) { return x > wts[i]; }) < keep;
        }

        bool none = true;
        for (size_t e = 0; e < rows.size(); e++) {
            none &= rows[e].empty() || !top[e];
            if (!top[e])
                rows[e].clear();
        }
        return none;
    }

    uint64_t dram_misses() const {
        uint64_t n = 0;
        for (auto& c : dram)
            n += c->misses;
        return n;
    }
};

template <int NL_, int NE_, int FF_, int D_> struct ExpertCacheT : ExpertCounts {
    static constexpr int NL = NL_;
    static constexpr int NE = NE_;
    static constexpr int FF = FF_;
    static constexpr int D = D_;
    static constexpr size_t CH = 64u << 20;   // upload / eviction buffer bytes per wave

    // A layer's exchange lock (upload policies): a lane that admits one step's routing job at a time; the rest wait
    // until unlock()
    struct Gate : Lane {
        mutex mu;
        deque<Job*> pending;
        bool held = false;

        static void ready(Job* j) {
            j->t_start = j->t_end = now_ns();
            complete(j);
        }

        void push(Job* j) override {
            {
                lock_guard lock(mu);
                if (held) {
                    pending.push_back(j);
                    return;
                }

                held = true;
            }

            ready(j);
        }

        void unlock() {
            Job* j = nullptr;
            {
                lock_guard lock(mu);
                if (pending.empty())
                    held = false;
                else {
                    j = pending.front();
                    pending.pop_front();
                }
            }

            if (j)
                ready(j);
        }
    } gate[NL];

    Lane* io = nullptr;   // the IO workers: file reads and DRAM copies
    atomic<int> reading{ 0 };   // the steps' bundle() calls in flight: the preload waits while there are any

    // the expert policy (expert_policy): misses computed on the CPU, or exchanged with the GPU cache
    bool upload = false;     // upload or hybrid: misses can be uploaded
    bool spare_slots = true; // CPU policy: spare slots for promotions (INK: none, every expert is resident)
    bool hybrid = false;     // only for steps with a prompt segment of at least min_prefill tokens
    int min_prefill = 128;   // expert_upload_min
    int min_rows = 1;        // expert_upload_rows: fewer routed rows than this compute on the CPU
    int prefill_rows = 0;    // expert_prefill_rows: min_rows for long prompt segments (0: min_rows)
    bool keep_host = false;  // expert_host_copies: uploaded experts keep their DRAM copy

    // expert_preload_all: every bundle in immutable DRAM, one block per layer, instead of the LRUs
    bool full = false;
    size_t full_bytes = 0;
    uint8_t* host_layer[NL] = {};
    bool host_pinned[NL] = {};
    atomic<uint64_t> full_hits{ 0 };

    // transfer counters (bytes)
    atomic<uint64_t> uploaded{ 0 };   // DRAM -> GPU
    atomic<uint64_t> demoted{ 0 };    // GPU -> DRAM

    // one layer's experts
    struct Layer {
        int gpu = 0;                      // the GPU that runs the layer
        int tg = 0;                       // format of the gate / up rows
        int td = 0;                       // format of the down rows
        size_t ldg = 0;                   // row bytes of gate / up
        size_t ldd = 0;                   // row bytes of down
        size_t bytes = 0;                 // a slot's bytes (0: a layer without experts, GLM's dense ones)
        int ng = 2;                       // groups of FF rows before the down rows: gate and up, or (no gate) up
        const fbr::Tensor* g = nullptr;   // the gate, up and down tensors (their files); u null: g holds gate | up (or up)
        const fbr::Tensor* u = nullptr;
        const fbr::Tensor* d = nullptr;

        uint8_t* slab = nullptr;                  // the slots on the GPU
        vector<int> slot = vector<int>(NE, -1);   // expert -> slot (-1: not resident)
        vector<int> ex;                           // slot -> expert
        int* dslot = nullptr;                     // device copy of slot

        vector<int> spares;      // CPU policy: the free slots promotions upload into (ex[s] == -1)
        uint64_t clock = 0;      // LRU clock of the slots (upload policies)
        uint64_t age[NE] = {};   // per slot: its last use

        size_t payload() const { return (size_t)ng * FF * ldg + (size_t)D * ldd; }   // a bundle's weights
    } L[NL];

    unique_ptr<atomic<uint32_t>[]> cnt{ new atomic<uint32_t>[NL * NE] };   // routings per (layer, expert)
    atomic<bool> on_gpu[NL * NE]{};                                        // residency telemetry, including live uploads
    string path;                                                           // the stats file

    // residency scores: per (layer, expert) the CPU time a resident copy saves (one read of its weights in each step that
    // uses it, then B per routed row), decayed with a half-life of HALF decode steps' time (a step of T tokens takes about
    // 1 + T / 32 of them, so a long prompt fades as fast as it ran): a step adds the layer's weight w per unit, and w grows
    // by 2^((1 + T / 32) / HALF) a step (rescaled when large). Seeded from cnt (seed); the fills and the promotions order
    // by them. The DRAM caches' prompt misses evict the lowest drec: the same with a step's units divided by its
    // 1 + T / 32 (what a copy in DRAM saves per unit of time), so a prompt's experts make way for each other before a
    // decode's
    static constexpr double HALF = 32, B = 0.45;
    unique_ptr<double[]> rec{ new double[NL * NE]() };
    unique_ptr<double[]> drec{ new double[NL * NE]() };
    double w[NL] = {};
    std::mutex rmu[NL];

    // cnt scaled to the scores' steady total (about 27 units a step over HALF / ln 2 steps)
    void seed() {
        for (int l = 0; l < NL; l++) {
            double t = 0;
            for (int e = 0; e < NE; e++)
                t += cnt[l * NE + e];
            for (int e = 0; e < NE; e++)
                drec[l * NE + e] = rec[l * NE + e] = t ? cnt[l * NE + e] * (27 * HALF / 0.6931) / t : 0;
            w[l] = 1;
        }
    }

    double score(int l, int e) const { return rec[l * NE + e] / w[l]; }
    double dram_score(int l, int e) const { return drec[l * NE + e] / w[l]; }

    // a step's routings of layer l, T tokens
    void recent(int l, const int* ids, int n, int T) {
        lock_guard lk(rmu[l]);
        double *r = &rec[l * NE], *d = &drec[l * NE];
        const double wd = w[l] / (1 + T / 32.0);
        uint8_t seen[NE] = {};
        for (int i = 0; i < n; i++) {
            const double u = seen[ids[i]] ? B : 1 + B;
            r[ids[i]] += u * w[l];
            d[ids[i]] += u * wd;
            seen[ids[i]] = 1;
        }
        w[l] *= exp2((1 + T / 32.0) / HALF);
        if (w[l] > 1e200) {
            for (int e = 0; e < NE; e++)
                r[e] /= w[l], d[e] /= w[l];
            w[l] = 1;
        }
    }
    uint64_t saved = 0;                                                    // the routings counted when it was last saved

    vector<CpuLane*> lane;                   // per CPU domain: its workers' queue (its DRAM cache: dram[d])

    // n CPU domains (lane[d] their queues), total cache bytes split evenly. CPU policy: misses of steps with prompt
    // tokens evict the lowest DRAM scores (drec), the rest the least recent
    void domains(const vector<CpuLane*>& lanes, size_t total) {
        lane = lanes;
        dram.clear();
        for (size_t d = 0; d < lanes.size(); d++) {
            dram.push_back(make_unique<fio::BlobLru>());
            dram.back()->pool = 16;
            if (!upload)
                dram.back()->score = [this](uint64_t k) { return dram_score((int)(k / NE), (int)(k % NE)); };
        }
        set_dram(total);
    }

    int dom(int e) const { return e % (int)dram.size(); }   // the CPU domain of expert e

    bool uploads(int a, int b) const {
        if (upload)
            for (int l = a; l < b; l++)
                if (!L[l].ex.empty() && L[l].ex.size() < NE)
                    return true;
        return false;
    }

    void set_dram(size_t total) {
        for (auto& c : dram)
            c->set_cap(full ? 0 : total / dram.size());
    }

    uint64_t dram_hits() const {
        uint64_t n = full_hits.load();
        for (auto& c : dram)
            n += c->hits;
        return n;
    }

    size_t dram_bytes() {
        if (full_bytes)
            return full_bytes;

        size_t n = 0;
        for (auto& c : dram) {
            lock_guard l(c->mu);
            n += c->used;
        }

        return n;
    }

    size_t duplicate_bytes() {
        if (full_bytes) {
            size_t n = 0;
            for (auto& y : L)
                n += y.ex.size() * y.bytes;
            return n;
        }

        size_t n = 0;
        for (auto& c : dram) {
            lock_guard lock(c->mu);
            for (auto& [key, b] : c->lru)
                if (L[key / NE].slot[key % NE] >= 0)
                    n += b->size();
        }

        return n;
    }

    // expert e of layer y from its files into dst (the slot layout without the pad)
    static void read_bundle(const Layer& y, size_t e, uint8_t* dst) {
        const size_t gu = FF * y.ldg, dd = D * y.ldd;
        const size_t ng = y.u ? 1 : y.ng;   // the gate (or up) tensor's row groups an expert
        fio::Req r[3] = { { y.g->f.get(), y.g->offset + e * gu * ng, gu * ng, dst },
                          { y.d->f.get(), y.d->offset + e * dd, dd, dst + y.ng * gu },
                          { y.u ? y.u->f.get() : nullptr, y.u ? y.u->offset + e * gu : 0, gu, dst + gu } };
        if (!fio::read_batch(r, y.u ? 3 : 2)) {
            fprintf(stderr, "cannot read expert %zu of %s\n", e, y.g->path.c_str());
            exit(1);
        }
    }

    // expert e of layer l through its domain's DRAM cache; count: a step's (the preload's not)
    fio::BlobLru::Blob bundle(int l, int e, bool count = true, bool prompt = false) {
        const Layer& y = L[l];
        reading += count;
        auto b = dram[dom(e)]->get((uint64_t)l * NE + e, y.payload(), [&](uint8_t* p) { read_bundle(y, e, p); }, count,
                                   prompt);
        if (count && --reading == 0)
            reading.notify_all();
        return b;
    }

    const uint8_t* preloaded(int l, int e) const { return host_layer[l] + (size_t)e * L[l].bytes; }

    // as many threads as IO workers, shared by the domains; the reads as spans of step `step`, a thread's on rows row0 ..
    // row0 + nrow - 1 (the IO workers', idle meanwhile)
    void preload_all(Spaces& spaces, const vector<CpuList>& cpus, uint32_t step, int row0, int nrow) {
        Space* layer_sp[NL] = {};
        for (int l = 0; l < NL; l++) {
            const size_t n = NE * L[l].bytes;
            if (!n)
                continue;
            layer_sp[l] = spaces.add("expert DRAM layer " + to_string(l), -2, n);
            host_layer[l] = layer_sp[l]->alloc(n, "all expert bundles");
            full_bytes += n;
        }

        vector<thread> threads;
        const int nd = (int)cpus.size(), per = (nrow + nd - 1) / nd;
        for (int d = 0; d < nd; d++) {
            auto next = make_shared<atomic<int>>(d);
            for (auto& t : spawn(per, cpus[d], false, [this, next, nd, step, row0, nrow, k0 = per * d](int i) {
                     for (int e; (e = next->fetch_add(nd)) < NE;) {
                         const uint64_t t0 = now_ns();
                         for (int l = 0; l < NL; l++) {
                             auto& y = L[l];
                             if (!y.bytes)
                                 continue;
                             auto* p = host_layer[l] + (size_t)e * y.bytes;
                             read_bundle(y, e, p);
                             const size_t payload = y.payload();
                             memset(p + payload, 0, y.bytes - payload);
                         }
                         g_tel.emit({ t0, now_ns(), step, (uint32_t)e, (uint16_t)(row0 + (k0 + i) % nrow), K_LOAD, 0, -1, 0 });
                     }
                 }))
                threads.push_back(std::move(t));
        }

        for (auto& t : threads)
            t.join();
        static const bool pin_on = [] {
            const char* v = getenv("FB_M5N_PIN");
            return !v || atoi(v) != 0;
        }();
        if (pin_on) {
            int npin = 0;
            size_t pin_cap = SIZE_MAX;
#ifdef _WIN32
            // On Windows, keep at least 24 GiB of free physical RAM untouched (ullAvailPhys is measured AFTER
            // preload_all already allocated & faulted the expert pages), and never pin more than half of TotalPhys.
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof ms;
            if (GlobalMemoryStatusEx(&ms)) {
                const size_t reserve_phys = 24ull << 30;
                const size_t half_total = (size_t)(ms.ullTotalPhys / 2);
                pin_cap = ms.ullAvailPhys >= reserve_phys ? half_total : 0;
            }
#endif
            size_t pinned_bytes = 0;
            for (int l = 0; l < NL; l++)
                if (layer_sp[l] && pinned_bytes + layer_sp[l]->cap <= pin_cap) {
                    host_pinned[l] = layer_sp[l]->pin();
                    if (host_pinned[l]) {
                        pinned_bytes += layer_sp[l]->cap;
                        npin++;
                    }
                }
            if (npin)
                printf("pinned %d of %d expert DRAM layers (%.2f GiB) for zero-copy H2D\n", npin, NL, pinned_bytes / (double)(1ull << 30));
        }
    }

    struct Swap {
        int slot, hot, cold;
        bool keep;
    };

    using Swaps = vector<Swap>;

    void choose(int l, const vector<int>& miss, int first, int count, Swaps& swaps, int* map, int* full) {
        Layer& y = L[l];
        std::fill(map, map + NE, -1);
        for (int i = first; i < std::min(first + count, (int)miss.size()); i++) {
            int slot = 0;
            for (int k = 1; k < (int)y.ex.size(); k++)
                if (y.age[k] < y.age[slot])
                    slot = k;
            const int hot = miss[i], cold = y.ex[slot];
            auto& cache = *dram[dom(cold)];
            bool keep = false;
            if (!this->full) {
                lock_guard lock(cache.mu);
                keep = cache.cap >= y.payload() && (!keep_host || !cache.at.count((uint64_t)l * NE + cold));
            }

            swaps.push_back({ slot, hot, cold, keep });
            y.slot[cold] = -1;
            y.slot[hot] = map[hot] = slot;
            on_gpu[l * NE + cold] = false;
            on_gpu[l * NE + hot] = true;
            y.ex[slot] = hot;
            y.age[slot] = ++y.clock;
        }

        std::copy(y.slot.begin(), y.slot.end(), full);
    }

    void fetch(int l, const Swap& swap, uint8_t* dst) {
        if (full) {
            const auto& y = L[l];
            memcpy(dst, preloaded(l, swap.hot), y.payload());
            full_hits++;
            return;
        }

        auto b = bundle(l, swap.hot);
        memcpy(dst, b->data(), b->size());
        if (!keep_host)
            dram[dom(swap.hot)]->erase((uint64_t)l * NE + swap.hot);
    }

    void retain(int l, const Swap& swap, const uint8_t* src) {
        heap::Scope scope(heap::Experts);
        if (!swap.keep)
            return;

        const Layer& y = L[l];
        const size_t n = y.payload();
        auto b = make_shared<vector<uint8_t>>(src, src + n);
        dram[dom(swap.cold)]->put((uint64_t)l * NE + swap.cold, b);
    }

    // each domain's cache filled with its hottest experts that no GPU holds, the hottest last (most recent), read by up to
    // 4 threads on that domain's CPUs (cpus[d]), which wait while a step reads (the disk is theirs); join the returned
    // threads to wait
    vector<thread> preload(const vector<CpuList>& cpus, bool background) {
        vector<thread> all;
        if (full)
            return all;

        const vector<int> o = order();
        for (size_t d = 0; d < dram.size(); d++) {
            auto list = make_shared<vector<int>>();
            size_t room = dram[d]->cap;
            for (int i : o) {
                const Layer& y = L[i / NE];
                const size_t n = y.payload();
                if (y.bytes && dom(i % NE) == (int)d && y.slot[i % NE] < 0 && n <= room) {
                    room -= n;
                    list->push_back(i);
                }
            }

            std::reverse(list->begin(), list->end());
            auto next = make_shared<atomic<size_t>>(0);
            for (auto& t : spawn(4, cpus[d], background, [this, list, next](int) {
                     for (size_t k; (k = (*next)++) < list->size();) {
                         for (int r; (r = reading.load()) > 0;)
                             reading.wait(r);
                         bundle((*list)[k] / NE, (*list)[k] % NE, false);
                     }
                 }))
                all.push_back(std::move(t));
        }

        return all;
    }

    void init(fbr::Model& m, const string& prefix = "") {   // prefix: of the tensor names (DSpark's "mtp.")
        for (int l = 0; l < NL; l++) {
            const string b = prefix + "blk." + to_string(l) + ".";
            if (!m.find(b + "ffn_down_exps.weight"))
                continue;
            const fbr::Tensor* gu = m.find(b + "ffn_gate_up_exps.weight");   // fused (Inkling)
            const fbr::Tensor* gt = gu ? gu : m.find(b + "ffn_gate_exps.weight");
            const fbr::Tensor& g = gt ? *gt : m.get(b + "ffn_up_exps.weight");   // no gate: up alone (M5N)
            const fbr::Tensor& d = m.get(b + "ffn_down_exps.weight");
            Layer& y = L[l];
            y.tg = g.type;
            y.td = d.type;
            y.ldg = g.nb1();
            y.ldd = d.nb1();
            y.g = &g;
            y.ng = gt ? 2 : 1;
            y.u = gu || !gt ? nullptr : &m.get(b + "ffn_up_exps.weight");
            y.d = &d;
            y.bytes = (y.payload() + 16 + 255) / 256 * 256;
        }

        for (int i = 0; i < NL * NE; i++)
            cnt[i] = 0;
    }

    // routings counted
    uint64_t total() const {
        uint64_t s = 0;
        for (int i = 0; i < NL * NE; i++)
            s += cnt[i];
        return s;
    }

    // the stats file: FBXS_MAGIC, NL, NE, then the counts (u32)
    void load(const string& p) {
        path = p;
        seed();
        std::ifstream f(p, std::ios::binary);

        uint32_t header[3] = {};
        if (!f.read((char*)header, sizeof(header)))
            return;
        if (header[0] != FBXS_MAGIC || header[1] != NL || header[2] != NE)
            return;

        vector<uint32_t> c(NL * NE);
        f.read((char*)c.data(), c.size() * sizeof(uint32_t));
        for (int i = 0; i < NL * NE; i++)
            cnt[i] = c[i];

        saved = total();
        seed();
    }

    void save() {
        if (path.empty())
            return;

        const uint64_t t = total();
        if (t == saved)
            return;

        const string pathtmp = path + ".tmp";
        std::ofstream tmp(pathtmp, std::ios::binary);

        uint32_t header[3] = { FBXS_MAGIC, NL, NE };
        tmp.write((char*)header, sizeof(header));

        vector<uint32_t> c(NL * NE);
        for (int i = 0; i < NL * NE; i++)
            c[i] = cnt[i];

        tmp.write((char*)c.data(), c.size() * sizeof(uint32_t));
        tmp.close();

        std::remove(path.c_str());
        std::rename(pathtmp.c_str(), path.c_str());

        saved = t;
    }

    // (layer, expert) as l * NE + e, the highest scores first; ties by expert index, then layer, so without counts every
    // layer gets the same share
    vector<int> order() const {
        vector<int> o(NL * NE);
        for (int i = 0; i < NL * NE; i++)
            o[i] = (i % NL) * NE + i / NL;
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return score(a / NE, a % NE) > score(b / NE, b % NE); });
        return o;
    }

    // greedy fill of each GPU's capacity with the hottest experts of its layers (gpu_of[l]); returns the routings covered.
    // CPU policy: a layer's first expert also takes its SP spare slots (for promotions; not without spares)
    uint64_t fill(const vector<int>& gpu_of, vector<size_t> cap, bool apply) {
        uint64_t hit = 0;
        int n[NL] = {};
        for (int i : order()) {
            const int l = i / NE, gd = gpu_of[l];
            if (!L[l].bytes)
                continue;
            const size_t need = L[l].bytes * (!upload && spare_slots && !n[l] ? 1 + SP : 1);
            if (cap[gd] < need)
                continue;

            cap[gd] -= need;
            n[l]++;
            hit += cnt[i] + 1;   // + 1: without counts, the number of resident experts
            if (apply) {
                L[l].slot[i % NE] = (int)L[l].ex.size();
                L[l].ex.push_back(i % NE);
                on_gpu[i] = true;
            }
        }

        for (int l = 0; l < NL && apply && !upload && spare_slots; l++)   // (ex.size() == NE would mean all resident)
            for (int k = 0; n[l] && k < std::min(SP, NE - 1 - n[l]); k++) {
                L[l].spares.push_back((int)L[l].ex.size());
                L[l].ex.push_back(-1);
            }
        return hit;
    }

    int resident_of(int l) const { return (int)(L[l].ex.size() - L[l].spares.size()); }

    int resident() const {
        int n = 0;
        for (int l = 0; l < NL; l++)
            n += resident_of(l);
        return n;
    }

    size_t bytes_on(int gd) const {
        size_t n = 0;
        for (auto& y : L)
            if (y.gpu == gd)
                n += y.ex.size() * y.bytes;
        return n;
    }

    // the resident slabs and slot maps
    void place(vector<Space*>& xs) {
        for (int l = 0; l < NL; l++) {
            Layer& y = L[l];
            y.slab = y.ex.empty() ? nullptr : xs[y.gpu]->alloc(y.ex.size() * y.bytes, "experts");
            y.dslot = (int*)xs[y.gpu]->alloc(NE * 4, "expert maps");
            CK(cudaSetDevice(y.gpu));
            CK(cudaMemcpy(y.dslot, y.slot.data(), NE * 4, cudaMemcpyHostToDevice));
            if (!full && !dram.empty())
                for (int e : y.ex)
                    if (e >= 0)
                        dram[dom(e)]->erase((uint64_t)l * NE + e);
        }
    }

    // reads slot bundles from the files into the pinned ring (IO lane), uploads each ring chunk (one H2D per run of
    // consecutive slots); a chunk's next fill waits for its previous upload. CH: the ring's chunk bytes (at least a bundle)
    Step* plan_load(Lane* io, vector<GpuLane*>& gpu, vector<uint8_t*>& ring, uint32_t id, size_t CH = TensorCache::CH) {
        auto* s = new Step;
        s->id = id;
        s->wave = -1;
        s->t0 = now_ns();
        const size_t K = TensorCache::K;
        vector<Job*> last(gpu.size() * K, nullptr);   // per ring slot: its last upload
        vector<size_t> nchunk(gpu.size(), 0);         // per GPU: chunks so far
        for (int l = 0; l < NL; l++) {
            Layer& y = L[l];
            if (y.ex.empty())
                continue;
            const int per = (int)std::max<size_t>(1, CH / y.bytes);   // slots per chunk
            for (int s0 = 0; s0 < (int)y.ex.size(); s0 += per) {
                const int ns = std::min(per, (int)y.ex.size() - s0);
                const size_t slot = nchunk[y.gpu]++ % K;
                uint8_t* buf = ring[y.gpu] + slot * CH;
                Job* rd = add_job(s, io, K_LOAD, l);
                rd->aux = (uint32_t)(ns * y.bytes);
                rd->cpu = [this, &y, l, s0, ns, buf](Job&, int) {
                    for (int i = 0; i < ns; i++) {
                        if (y.ex[s0 + i] < 0)
                            continue;   // a spare slot
                        if (full)
                            memcpy(buf + i * y.bytes, preloaded(l, y.ex[s0 + i]), y.bytes);
                        else
                            read_bundle(y, (size_t)y.ex[s0 + i], buf + i * y.bytes);
                    }
                };

                if (Job* p = last[y.gpu * K + slot])
                    edge(p, rd);
                Job* up = add_job(s, gpu[y.gpu], K_COPY, l, 1);
                up->what = C_XIN;
                uint8_t* dst = y.slab + (size_t)s0 * y.bytes;
                const size_t n = ns * y.bytes;
                up->gpu = [dst, buf, n](Job&, void* st) { CK(cudaMemcpyAsync(dst, buf, n, cudaMemcpyHostToDevice, (cudaStream_t)st)); };
                up->aux = (uint32_t)n;
                edge(rd, up);
                last[y.gpu * K + slot] = up;
            }
        }

        return s;
    }

    // Promotions alongside the running steps (CPU policy). Per layer up to one a spare slot: the j-th highest scoring
    // expert that is not resident replaces the j-th lowest resident one when their scores differ by more than Z times
    // their noise (Poisson: the root of their sum), the largest margins first. A bundle goes to a spare slot (an IO
    // worker into a ring of RING pinned bundles, then the GPU's h2d stream), then a patch of the slot map on the compute
    // stream that runs the layer: steps launched before it use the old residency, later ones the new. The host maps
    // change at once (the next plan builds on them); the cold experts' slots are spares again only after the plan, and
    // reused only after the steps in flight when its patch ran (the conductor's fence). One plan in flight at a time.
    // With DRAM caches (no full preload) a cold expert goes back into its cache from its slot (the d2h stream into a
    // ring of BACK pinned bundles, then an IO worker), one with each hot expert's read
    static constexpr int SP = 8;         // spare slots a layer
    static constexpr int PB = SP * NL;   // swaps a plan at most
    static constexpr int RING = 32;      // pinned bundles
    static constexpr int BACK = 8;       // pinned bundles of demoted experts
    static constexpr double Z = 1.5;     // noise multiple (lower adapts faster, higher churns less under load)
    uint8_t* ring = nullptr;             // RING pinned bundles
    uint8_t* back = nullptr;             // BACK pinned bundles (DRAM caches only)
    vector<int64_t*> patch;              // per GPU: 2 * PB (address, value) pairs, mapped pinned

    Step* plan_promote(Lane* io, vector<GpuLane*>& gpu, uint32_t id) {
        struct Cand {
            double gap;
            int l, h, c;
        };
        vector<Cand> cs;
        vector<pair<double, int>> hot, cold;
        for (int l = 0; l < NL; l++) {
            const Layer& y = L[l];
            const int k = (int)y.spares.size();
            if (!k)
                continue;

            hot.clear();
            cold.clear();
            {
                lock_guard lk(rmu[l]);   // the running steps' routings add to rec
                for (int e = 0; e < NE; e++)
                    (y.slot[e] < 0 ? hot : cold).push_back({ score(l, e), e });
            }

            const int m = std::min({ k, (int)hot.size(), (int)cold.size() });
            std::partial_sort(hot.begin(), hot.begin() + m, hot.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::partial_sort(cold.begin(), cold.begin() + m, cold.end());
            for (int j = 0; j < m; j++) {
                const double a = hot[j].first, b = cold[j].first, gap = a - b - Z * sqrt(a + b + 1);
                if (gap <= 0)
                    break;

                cs.push_back({ gap, l, hot[j].second, cold[j].second });
            }
        }

        if (cs.empty())
            return nullptr;

        std::sort(cs.begin(), cs.end(), [](auto& a, auto& b) { return a.gap > b.gap; });
        Step* s = new Step;
        s->id = id;
        s->wave = -1;
        s->t0 = now_ns();
        vector<int> np(gpu.size(), 0);
        vector<vector<Job*>> ups(gpu.size());
        vector<Job*> sent;              // every upload in plan order: a ring bundle is read again after its last upload
        vector<Job*> kept;              // every demoted bundle's copy into DRAM, in plan order
        vector<pair<int, int>> freed;   // (layer, slot): spares after this plan
        size_t stride = 0;
        Job* prev = nullptr;   // the reads one after another: one IO worker's memory bandwidth, the rest free for the steps
        for (auto& y : L)
            stride = std::max(stride, (y.bytes + 4095) / 4096 * 4096);
        for (int n = 0; n < (int)cs.size() && n < PB; n++) {
            const int l = cs[n].l, h = cs[n].h, c = cs[n].c;
            Layer& y = L[l];
            const int to = y.spares.back(), from = y.slot[c];
            y.spares.pop_back();
            const size_t nb = y.payload();
            if (full && host_pinned[l]) {
                Job* up = add_job(s, gpu[y.gpu], K_COPY, l, 1);
                up->what = C_XIN;
                uint8_t* dst = y.slab + (size_t)to * y.bytes;
                const uint8_t* src = preloaded(l, h);
                up->gpu = [dst, src, nb](Job&, void* st) { CK(cudaMemcpyAsync(dst, src, nb, cudaMemcpyHostToDevice, (cudaStream_t)st)); };
                up->aux = (uint32_t)nb;
                ups[y.gpu].push_back(up);
            } else {
                const size_t rn = sent.size();
                uint8_t* buf = ring + (rn % RING) * stride;
                Job* rd = add_job(s, io, K_LOAD, l);   // immutable preload, else the DRAM cache (moves to the GPU), else files
                rd->aux = (uint32_t)nb;
                rd->cpu = [this, &y, l, h, buf, nb](Job& j, int) {
                    j.kind = K_COPY;   // in the timeline a load only when it reads the files
                    if (full)
                        memcpy(buf, preloaded(l, h), nb);
                    else if (auto bb = dram[dom(h)]->find((uint64_t)l * NE + h))
                        memcpy(buf, bb->data(), nb);
                    else {
                        j.kind = K_LOAD;
                        read_bundle(y, h, buf);
                        n_promo_read++;
                    }
                    if (!full)
                        dram[dom(h)]->erase((uint64_t)l * NE + h);
                };

                Job* up = add_job(s, gpu[y.gpu], K_COPY, l, 1);
                up->what = C_XIN;
                uint8_t* dst = y.slab + (size_t)to * y.bytes;
                up->gpu = [dst, buf, nb](Job&, void* st) { CK(cudaMemcpyAsync(dst, buf, nb, cudaMemcpyHostToDevice, (cudaStream_t)st)); };
                up->aux = (uint32_t)nb;
                edge(rd, up);
                if (prev)
                    edge(prev, rd);
                if (rn >= RING)
                    edge(sent[rn - RING], rd);
                prev = rd;
                sent.push_back(up);
                ups[y.gpu].push_back(up);
                if (back && dram[dom(c)]->cap >= nb) {
                    uint8_t* bb = back + (kept.size() % BACK) * stride;
                    const uint8_t* src = y.slab + (size_t)from * y.bytes;
                    Job* dn = add_job(s, gpu[y.gpu], K_COPY, l, 2);
                    dn->what = C_XOUT;
                    dn->gpu = [bb, src, nb](Job&, void* st) { CK(cudaMemcpyAsync(bb, src, nb, cudaMemcpyDeviceToHost, (cudaStream_t)st)); };
                    dn->aux = (uint32_t)nb;
                    Job* kp = add_job(s, io, K_COPY, l);
                    kp->cpu = [this, l, c, bb, nb](Job&, int) {
                        heap::Scope scope(heap::Experts);
                        auto b = dram[dom(c)]->blob(nb);
                        memcpy(b->data(), bb, nb);
                        dram[dom(c)]->put((uint64_t)l * NE + c, b);
                    };

                    edge(rd, dn);
                    edge(dn, kp);
                    if (kept.size() >= BACK)
                        edge(kept[kept.size() - BACK], dn);
                    kept.push_back(kp);
                }
            }
            int64_t* pt = patch[y.gpu] + 4 * np[y.gpu]++;
            pt[0] = (int64_t)(y.dslot + h);
            pt[1] = to;
            pt[2] = (int64_t)(y.dslot + c);
            pt[3] = -1;
            y.slot[h] = to;
            y.slot[c] = -1;
            y.ex[to] = h;
            y.ex[from] = -1;
            freed.push_back({ l, from });
            on_gpu[l * NE + c] = false;
            on_gpu[l * NE + h] = true;
            n_promo++;
        }

        for (auto [l, slot] : freed)
            L[l].spares.push_back(slot);
        for (size_t g = 0; g < gpu.size(); g++) {
            if (!np[g])
                continue;

            Job* pj = add_job(s, gpu[g], K_LOAD, -1, 0);
            pj->gpu = [p = patch[g], n = 2 * np[g]](Job&, void* st) { op_patch(p, n, (cudaStream_t)st); };
            for (Job* up : ups[g])
                edge(up, pj);
        }

        return s;
    }

    // every layer's device slot map against the host's, and the first 4 KiB of every resident slot against its expert
    // (nothing in flight)
    int verify_all() {
        int bad = 0;
        for (int l = 0; l < NL; l++) {
            Layer& y = L[l];
            if (y.ex.empty())
                continue;

            vector<int> m(NE);
            CK(cudaSetDevice(y.gpu));
            CK(cudaMemcpy(m.data(), y.dslot, NE * 4, cudaMemcpyDeviceToHost));
            bad += m != y.slot;
            for (int s = 0; s < (int)y.ex.size(); s++) {
                const int e = y.ex[s];
                if (e < 0)
                    continue;

                vector<uint8_t> a(4096), b(4096);
                CK(cudaMemcpy(a.data(), y.slab + (size_t)s * y.bytes, a.size(), cudaMemcpyDeviceToHost));
                if (full)
                    memcpy(b.data(), preloaded(l, e), b.size());
                else if (!y.g->read((size_t)e * FF * y.ldg * (y.u ? 1 : y.ng), b.size(), b.data()))
                    continue;
                bad += memcmp(a.data(), b.data(), a.size()) != 0 || y.slot[e] != s;
            }
        }

        return bad;
    }

    // compares the first and last resident bundle of every layer with the files
    int verify() {
        int bad = 0;
        for (int l = 0; l < NL; l++) {
            Layer& y = L[l];
            if (y.ex.empty())
                continue;

            for (int s : { 0, (int)y.ex.size() - 1 }) {
                if (y.ex[s] < 0)
                    continue;
                vector<uint8_t> a(D * y.ldd), b(a.size());
                CK(cudaSetDevice(y.gpu));
                CK(cudaMemcpy(a.data(), y.slab + (size_t)s * y.bytes + y.ng * FF * y.ldg, a.size(), cudaMemcpyDeviceToHost));
                if (!y.d->read((size_t)y.ex[s] * D * y.ldd, b.size(), b.data()) || memcmp(a.data(), b.data(), a.size())) {
                    bad++;
                    fprintf(stderr, "expert mismatch L%d slot %d\n", l, s);
                }
            }
        }

        return bad;
    }
};

using ExpertCache = ExpertCacheT<qfn::Flash::NL, qfn::Flash::NE, qfn::Flash::FF, qfn::Flash::D>;
