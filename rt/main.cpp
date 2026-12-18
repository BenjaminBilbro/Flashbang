// Flashbang engine: startup, the conductor loop, and the test / bench modes (RUNTIME.md).
//   flashbang [--mode serve|test|bench|kbench|vision|image|dream|histograms|models|settings] [--config <file>] [--<setting> <value> ...]
//   settings: rt/config.h (the file, the UI's Settings page, or --<setting> on the command line)
//   test:   [--golden <golden.txt>] [--incr 1] [--batch N]
//           argmax agreement with reference goldens: teacher-forced in one step per case, or with --incr 1 / --batch N
//           prefill then decode steps, N cases at once over the waves
//   bench:  [--streams 8] [--gen 128] [--prompts <file: a line of token ids per prompt> | --prompt-len N]
//           [--temp 0] [--top-k 0] [--top-p 1]: sampling (greedy by default; each request seeded by its id)
//           streams sequences, gen tokens each, no front end, then a throughput summary
//           [--late <file: a line of token ids> [--late-at 10]]: that prompt arrives late-at seconds into the measured
//           pass; decode rates and token gaps before and during its prefill
//   kbench: [--op all|list|<op,...>] [--T 1,8,256] [--reps 20] [--pos 2048] [--json <file>] [--graph 0|1] [--cold 0|1]
//           GPU ops one at a time on the model's weights
//   vision: --image <file: int32 width, height, then RGB bytes> -> <file>.f32, the encoder's embeddings
//   image:  --image_model <package> --image <file: width, height, steps, previews, seed and the prompt's tokens> -> <file>.ppm
//           [--image_loras <file: the LoRAs, rt/lora.h>]
//   dream:  --image_model <FLUX 3 package> --image <file: prompts to encode, pictures to paint from such rows> (rt/dream.h)
//   histograms: every tensor's sorted values, a JSON line each (tool/histograms.py)
//   models: the supported models as JSON (the front end's list); the only argument
//   settings: [--set <{"key":"value", ...}>] the front end's Settings page while no engine runs: saves the changes as the
//           UI's (the model's section by --model's name), then prints the settings as JSON (the restart list: what changed)
//   any mode: [--trace <file.csv>]: every telemetry span of the run, for tool/trace.py
// serve: the model as layer stages over the GPUs (and QFN's non-resident experts on the CPU), requests from the front
//        end over shared memory (--ipc). Up to `slots` sequences at once, split over `waves` steps in flight; a step
//        batches its wave's decode tokens and prompt chunks; images go through the vision encoder (rt/vision.h)
#define FB_HEAP_OVERRIDE
#include "heap.h"
#include "kbench.h"
#ifndef _WIN32
#include "../src/profiler.h"   // FB_PROF=<file>: bench samples every thread in its timed phase
#endif
#include "dense.h"
#include "dsf.h"
#include "ink.h"
#include "glm.h"
#include "m5n.h"
#include "dsf_vision.h"
#include "glm_vision.h"
#include "m5n_vision.h"
#include "config.h"
#include "gpus.h"
#include "net.h"
#include "dream.h"
#include "imager.h"
#include "inspect.h"
#include "../model/models.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#ifdef _WIN32
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")
#else
#include <signal.h>
#include <sys/resource.h>
#endif

Glue g_glue = glue_base();

// What the conductor's expert-model code paths need of a model: its stages' types and shape, the bytes the UI's KV
// viewers and the automatic slot count go by, and where a layer split may fall. QFN's (the dense models go through its
// paths with their own dn:: stages), DSF's (rt/dsf.h) and INK's (rt/ink.h). DONE: a step's chain index once it is done.
// QfnArchT takes the model's shape (model/qwen-*.h).
template <class S> struct QfnArchT {
    using Model = qfn::ModelT<S>;
    using Pipe = qfn::PipeT<S>;
    using XC = typename Model::ExpertCache;
    using Vision = vis::Encoder;
    static constexpr bool qfn = true, dsf = false, ink = false, glm = false, m5n = false;
    static constexpr const char* kind = "qfn";
    static constexpr int NL = S::NL, NE = S::NE, TOPK = S::TOPK, NV = S::NV, D = S::D, DONE = NL + 1;
    // a token's K and V; a page's indexer region; a slot's recurrent state (GDN states, conv tails in f32, the n-gram history)
    static size_t token_bytes(int kvt) { return (size_t)S::NATT * 2 * S::AKV * S::AD * kv_bytes(kvt); }
    static size_t page_extra() { return (size_t)S::NATT * IPAGE * 4; }
    static size_t slot_bytes(int sfmt, int) {
        return (size_t)S::NGDN * S::GV * S::GD * S::GD * (sfmt ? 2 : 4) + ((size_t)S::NGDN * 3 * S::QKV + 9 * S::DR) * 4;
    }
    // what a slot costs over the GPUs, for the automatic slot count: its GDN state and 12 KV pages
    static size_t slot_auto(int sfmt, int kvt, int ndev) {
        return (size_t)S::NGDN * (3 * S::QKV * 4 + (size_t)S::GV * S::GD * S::GD * (sfmt ? 2 : 4)) / ndev +
               (size_t)S::NATT * 12 * KP * S::AKV * S::AD * 2 * kv_bytes(kvt) / ndev;
    }
    static bool cut_ok(const Model&, int) { return true; }
    static const char* gemv_weight() { return "attn_qkv"; }
};
using QfnArch = QfnArchT<qfn::Flash>;

struct DsfArch {
    using Model = dsf::Model;
    using Pipe = dsf::Pipe;
    using XC = dsf::XCache;
    using Vision = dsf::Vision;
    static constexpr bool qfn = false, dsf = true, ink = false, glm = false, m5n = false;
    static constexpr const char* kind = "dsf";
    static constexpr int NL = dsf::NL, NE = dsf::NE, TOPK = dsf::TOPK, NV = dsf::NV, D = dsf::D, DONE = NL + 1;
    // a token's latents and index keys over the KV sources (layers 2, 8, 14 at 2:1, 20 at 1:1); a slot's window rings
    // (DSpark's too) and compressor tails
    static size_t token_bytes(int kvt) { return (size_t)(3 * (dsf::AD + dsf::ID) / 2 + dsf::AD + dsf::ID) * kv_bytes(kvt); }
    static size_t page_extra() { return 0; }
    static size_t slot_bytes(int, int kvt) {
        return (size_t)(dsf::NL + dsf::SNB) * dsf::RING * dsf::AD * kv_bytes(kvt) + 3 * 2 * dsf::AD * 4 * DSF_TG;
    }
    static size_t slot_auto(int sfmt, int kvt, int ndev) { return (slot_bytes(sfmt, kvt) + 12 * KP * token_bytes(kvt)) / ndev; }
    // a stage boundary at layer b: no layer from b on reads the picks of a layer before it, or the latents of a 2:1
    // source before it; a 1:1 source's latents (and its candidate blocks) are copied to the later stages that read them
    // (dsf::Model::msrc), so the decoder (layers 20-39, source 20) may split where it picks anew (24, 28, 32, 36)
    static bool cut_ok(const Model& m, int b) {
        for (int l = b; l < dsf::NL; l++)
            if (m.ratio[l]) {
                const int s = m.kvsrc[l];
                if (m.topsrc[l] < b || (s < b && m.ratio[s] != 1) || (m.cand >= 0 && m.cand < b && l > m.cand && m.cand != s))
                    return false;
            }
        return true;
    }
    static const char* gemv_weight() { return "attn_q_b"; }
};

struct InkArch {
    using Model = ink::Model;
    using Pipe = ink::Pipe;
    using XC = ink::XCache;
    using Vision = ink::Vision;
    static constexpr bool qfn = false, dsf = false, ink = true, glm = false, m5n = false;
    static constexpr const char* kind = "ink";
    static constexpr int NL = ink::NL, NE = ink::NE, TOPK = ink::TOPK, NV = ink::NV, D = ink::D, DONE = ink::DONE;
    // a token's K and V rows of the 8 global visits; a slot's window rings (40 visits) and convolution rings
    static size_t token_bytes(int kvt) { return (size_t)(ink::NVIS - ink::Model::windows_before(ink::NVIS)) * 2 * ink::KVD * kv_bytes(kvt); }
    static size_t page_extra() { return 0; }
    static size_t slot_bytes(int, int kvt) {
        return (size_t)ink::NVIS * ink::NRB * 4 + (size_t)ink::Model::windows_before(ink::NVIS) * ink::NWB * kv_bytes(kvt);
    }
    static size_t slot_auto(int sfmt, int kvt, int ndev) { return (slot_bytes(sfmt, kvt) + 12 * KP * token_bytes(kvt)) / ndev; }
    // a stage boundary outside the loop: its passes share their layers' weights
    static bool cut_ok(const Model&, int b) { return b <= ink::CS || b >= ink::CE; }
    static const char* gemv_weight() { return "attn_q"; }
};

struct GlmArch {
    using Model = glm::Model;
    using Pipe = glm::Pipe;
    using XC = glm::XCache;
    using Vision = glm::Vision;
    static constexpr bool qfn = false, dsf = false, ink = false, glm = true, m5n = false;
    static constexpr const char* kind = "glm";
    static constexpr int NL = glm::NL, NE = glm::NE, TOPK = glm::TOPK, NV = glm::NV, D = glm::D, DONE = NL + 1;
    // a token's latent, index key, pool gate and a quarter of a pooled key in each of the 11 attention layers; a slot's
    // KDA states and convolution tails
    static size_t token_bytes(int kvt) { return (size_t)glm::NATT * (glm::AD + 2 * glm::ID + glm::ID / glm::POOL) * kv_bytes(kvt); }
    static size_t page_extra() { return 0; }
    static size_t slot_bytes(int sfmt, int) { return (size_t)glm::NKDA * ((size_t)glm::KH * glm::KD * glm::KD * (sfmt ? 2 : 4) + 9 * glm::KQ * 4); }
    static size_t slot_auto(int sfmt, int kvt, int ndev) { return (slot_bytes(sfmt, kvt) + 12 * KP * token_bytes(kvt)) / ndev; }
    static bool cut_ok(const Model&, int) { return true; }
    static const char* gemv_weight() { return "attn_output"; }
};

struct M5nArch {
    using Model = m5n::Model;
    using Pipe = m5n::Pipe;
    using XC = m5n::XCache;
    using Vision = m5n::Vision;
    static constexpr bool qfn = false, dsf = false, ink = false, glm = false, m5n = true;
    static constexpr const char* kind = "m5n";
    static constexpr int NL = m5n::NL, NE = m5n::NE, TOPK = m5n::TOPK, NV = m5n::NV, D = m5n::D, DONE = NL + 1;
    // a token's K, V and index key in each of the 8 attention blocks; a slot's GDP states and convolution tails
    static size_t token_bytes(int kvt) { return (size_t)m5n::NATT * (2 * m5n::AD + m5n::ID) * kv_bytes(kvt); }
    static size_t page_extra() { return 0; }
    static size_t slot_bytes(int sfmt, int) { return (size_t)m5n::NGDP * (m5n::GS * (sfmt ? 2 : 4) + 3 * m5n::GC * 4); }
    static size_t slot_auto(int sfmt, int kvt, int ndev) { return (slot_bytes(sfmt, kvt) + 12 * KP * token_bytes(kvt)) / ndev; }
    static bool cut_ok(const Model&, int) { return true; }
    static const char* gemv_weight() { return "attn_output"; }
};

// this process's CPU time, user + kernel, all threads
static double cpu_seconds() {
#ifdef _WIN32
    FILETIME a, b, k, u;
    GetProcessTimes(GetCurrentProcess(), &a, &b, &k, &u);
    const double kt = (double)((uint64_t)k.dwHighDateTime << 32 | k.dwLowDateTime);
    const double ut = (double)((uint64_t)u.dwHighDateTime << 32 | u.dwLowDateTime);
    return (kt + ut) * 1e-7;
#else
    rusage r;
    getrusage(RUSAGE_SELF, &r);
    return r.ru_utime.tv_sec + r.ru_stime.tv_sec + (r.ru_utime.tv_usec + r.ru_stime.tv_usec) * 1e-6;
#endif
}

// the machine's RAM: available now (free and reclaimable) and in all, bytes
static void host_memory(size_t& avail, size_t& total) {
#ifdef _WIN32
    MEMORYSTATUSEX m{ sizeof(m) };
    GlobalMemoryStatusEx(&m);
    avail = (size_t)m.ullAvailPhys;
    total = (size_t)m.ullTotalPhys;
#else
    avail = total = 0;
    std::ifstream f("/proc/meminfo");
    for (string k, unit; f >> k;) {
        size_t v = 0;
        f >> v >> unit;
        if (k == "MemAvailable:")
            avail = v << 10;
        else if (k == "MemTotal:")
            total = v << 10;
    }
#endif
}

// what to keep free of RAM beside the engine (the OS, the other programs, no paging): an eighth of it, at least 16 GiB or a
// quarter of a smaller RAM
static size_t ram_reserve(size_t total) {
    return std::max(std::min<size_t>(16ull << 30, total / 4), total / 8);
}

// Windows (WDDM): per GPU, this process's video memory budget and usage. The OS keeps part of each GPU out of the
// budget (past it, it pages the process's VRAM out to system RAM), and CUDA's free memory is the budget's
struct WddmBudget {
#ifdef _WIN32
    vector<IDXGIAdapter3*> ad;   // per CUDA device, by its LUID (null: TCC, or no such adapter)
#endif

    void init(int ndev) {
#ifdef _WIN32
        IDXGIFactory4* f = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f)))
            return;

        for (int d = 0; d < ndev; d++) {
            cudaDeviceProp p;
            CK(cudaGetDeviceProperties(&p, d));
            LUID luid;
            memcpy(&luid, p.luid, sizeof(luid));
            IDXGIAdapter3* a = nullptr;
            if (p.tccDriver || FAILED(f->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), (void**)&a)))
                a = nullptr;
            ad.push_back(a);
        }

        f->Release();
#endif
    }

    // [{"budget":bytes,"usage":bytes} or null, per GPU]; empty when no GPU has one
    string json() {
        string j;
#ifdef _WIN32
        bool any = false;
        for (IDXGIAdapter3* a : ad) {
            DXGI_QUERY_VIDEO_MEMORY_INFO m;
            const bool ok = a && SUCCEEDED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m));
            j += (j.empty() ? "[" : ",") +
                 (ok ? "{\"budget\":" + to_string(m.Budget) + ",\"usage\":" + to_string(m.CurrentUsage) + "}" : string("null"));
            any |= ok;
        }

        if (!any)
            return "";
        j += "]";
#endif
        return j;
    }
};

// the hello frame's JSON: the telemetry rows, the job kinds, the copies' names, the clock, the mode, and `extra`
// (",key:value ...")
static string hello_json(const string& mode, const string& extra) {
    string j = "{\"rows\":[";
    {
        lock_guard l(g_tel.mu);
        for (size_t i = 0; i < g_tel.rows.size(); i++)
            j += (i ? "," : "") + string("{\"name\":\"") + g_tel.rows[i].first + "\",\"group\":\"" + g_tel.rows[i].second + "\"}";
    }

    j += "],\"kinds\":[";
    for (int k = 0; k < K_COUNT; k++)
        j += (k ? ",\"" : "\"") + string(kKindNames[k]) + "\"";
    j += "],\"copies\":[";
    for (int k = 0; k < C_COUNT; k++)
        j += (k ? ",\"" : "\"") + string(kCopyNames[k]) + "\"";
    char tail[160];
    snprintf(tail, sizeof(tail), "],\"now\":%llu,\"mode\":\"%s\"", (unsigned long long)now_ns(), mode.c_str());
    return j + tail + extra + "}";
}

// a device for the hello's memory record: available its VRAM free at the start
static string device_json(int d, size_t available) {
    cudaDeviceProp prop;
    char bus[32] = {};
    CK(cudaGetDeviceProperties(&prop, d));
    CK(cudaDeviceGetPCIBusId(bus, sizeof(bus), d));
    return string("{\"name\":\"") + Config::esc(prop.name) + "\",\"gpu\":" + to_string(gpu_no(d)) + ",\"pci\":\"" + bus +
           "\",\"total\":" + to_string(prop.totalGlobalMem) + ",\"available\":" + to_string(available) + "}";
}

// telemetry frames, stats and step accounting; polled by the conductor
struct Pump {
    Net& net;
    CpuPool* pool = nullptr;   // the CPU workers: a hop is between a GPU lane and any of its queues
    ExpertCounts* xc = nullptr;
    function<string()> cache_stats;
    function<string()> graph_stats;   // per GPU: its graph cache blocked (VRAM), kernel launches without a graph
    function<string()> wddm_stats;    // per GPU: the WDDM video memory budget and usage (Windows; empty: none)

    // telemetry rows, and what the stats report
    int crow = 0;   // the conductor's row
    int wrow = 0;   // wave 0's row (the other waves' follow)
    int waves = 1, workers = 0;
    int active = 0, queued = 0, slots = 0;   // sequences, set by the conductor
    string phase;                            // what the start is doing (empty: requests run)

    vector<Ev> evs;                                               // telemetry drained for a frame
    string buf;                                                   // the frame
    uint64_t t_tel = now_ns(), t_stat = t_tel, t_print = t_tel;   // the last telemetry frame, stats record, stats print

    // counts since the last stats record
    uint64_t n_steps = 0, n_tok = 0;          // steps, their tokens
    uint64_t n_gen = 0, n_pre = 0;            // output tokens delivered (including accepted drafts), prompt tokens
    uint64_t n_gc = 0, n_cg = 0;              // hops GPU -> CPU, CPU -> GPU
    uint64_t n_draft = 0, n_accept = 0;       // MTP drafts, those kept
    double sum_step = 0;                      // step ms
    double sum_gc = 0, sum_cg = 0;            // hop us
    uint64_t all_draft = 0, all_accept = 0;   // MTP drafts over the whole run
    uint64_t all_copy = 0, all_copy_acc = 0;  // of them, copied ones (rt/copy.h)
    uint64_t was_miss = 0, was_promo = 0;     // the expert cache's misses and promotions at the last stats record

    FILE* trace = nullptr;   // --trace: every span of the run, plus the JSON records, as CSV
    uint64_t trace_t0 = 0;

    explicit Pump(Net& n) : net(n) {}

    // percent of the routings since the last call that found their expert resident
    double xhit() {
        if (!xc)
            return 0;

        const uint64_t h = xc->n_hit.exchange(0), a = xc->n_all.exchange(0);
        return a ? 100.0 * h / a : 0.0;
    }

    void trace_open(const string& path) {
        if (!(trace = fopen(path.c_str(), "w"))) {
            fprintf(stderr, "cannot write %s\n", path.c_str());
            return;
        }

        trace_t0 = now_ns();
        fprintf(trace,
                "# Flashbang trace: every telemetry span of the run (tool/trace.py summarizes it)\n"
                "# t0_ns: %llu (the \"t\" of the records is in ns of the same clock)\n# lanes:",
                (unsigned long long)trace_t0);
        {
            lock_guard l(g_tel.mu);
            for (auto& r : g_tel.rows)
                fprintf(trace, " %s", lane(r.first).c_str());
        }

        fprintf(trace, "\n# records: '#step {...}' a step's segments [slot, request, tokens, first position, prompt chunk], "
                       "'#seq {...}' a sequence admitted / done, '#stats {...}' every 250 ms, '#mem [...]' memory spaces\n"
                       "# events: t_us from the start of the run, dur_us, lane, kind, layer (blank: none), step id, n = bytes "
                       "(copy), tokens (step), work item (CPU / IO lanes)\nt_us,dur_us,lane,kind,layer,step,n\n");
    }

    // a lane's name for the trace: lower case, dots for spaces
    static string lane(string s) {
        for (auto& c : s)
            c = c == ' ' ? '.' : (char)tolower(c);
        return s;
    }

    // a JSON record to the front end and the trace
    void note(uint16_t type, const string& js) {
        net.send(type, js.data(), js.size());
        if (trace)
            fprintf(trace, "#%s %s\n", type == F_STEP ? "step" : type == F_SEQ ? "seq" : type == F_MEM ? "mem" : "stats", js.c_str());
    }

    // every 5 ms the telemetry spans (to the front end and the trace), every 250 ms a stats record
    void tick() {
        const uint64_t t = now_ns();
        if (t - t_tel > 5000000) {
            t_tel = t;
            g_tel.drain(evs);
            if (!evs.empty()) {
                if (net.connected && net.events) {
                    buf.resize(8 + evs.size() * sizeof(Ev));
                    memcpy(&buf[0], &t, 8);
                    memcpy(&buf[8], evs.data(), evs.size() * sizeof(Ev));
                    net.send(F_EVENTS, buf.data(), buf.size());
                }

                if (trace) {
                    lock_guard l(g_tel.mu);
                    for (const Ev& e : evs) {
                        if (e.flags & 2 || e.row >= g_tel.rows.size())
                            continue;

                        fprintf(trace, "%lld,%llu,%s,%s,", ((long long)e.t0 - (long long)trace_t0) / 1000,
                                (unsigned long long)(e.t1 - e.t0) / 1000, lane(g_tel.rows[e.row].first).c_str(), kKindNames[e.kind]);
                        if (e.layer >= 0)
                            fprintf(trace, "%d", e.layer);
                        fprintf(trace, ",%u,", e.step);
                        if (e.aux)
                            fprintf(trace, "%u", e.aux);
                        fputc('\n', trace);
                    }
                }
            }
        }

        if (t - t_stat > 250000000) {
            const double dt = (t - t_stat) / 1e9;
            char js[640];
            snprintf(
                js, sizeof(js),
                "{\"t\":%llu,\"steps_s\":%.2f,\"tok_s\":%.1f,\"gen_s\":%.1f,\"prefill_s\":%.1f,\"step_ms\":%.2f,\"hop_gpu_cpu_us\":%.1f,"
                "\"hop_cpu_gpu_us\":%.1f,\"waves\":%d,\"workers\":%d,\"expert_hit\":%.1f,\"promoted\":%llu,"
                "\"active\":%d,\"queued\":%d,\"slots\":%d,\"drafts_s\":%.1f,\"mtp_accept\":%.1f,\"miss_s\":%.1f,\"promo_s\":%.2f,"
                "\"xreads\":%llu}",
                (unsigned long long)t, n_steps / dt, n_tok / dt, n_gen / dt, n_pre / dt, n_steps ? sum_step / n_steps : 0.0,
                n_gc ? sum_gc / n_gc : 0.0, n_cg ? sum_cg / n_cg : 0.0, waves, workers, xhit(), xc ? (unsigned long long)xc->n_promo : 0ull,
                active, queued, slots, n_draft / dt, n_draft ? 100.0 * n_accept / n_draft : 0.0, xc ? (xc->n_miss - was_miss) / dt : 0.0,
                xc ? (xc->n_promo - was_promo) / dt : 0.0, xc ? (unsigned long long)xc->dram_misses() : 0ull);
            if (xc)
                was_miss = xc->n_miss, was_promo = xc->n_promo;
            string record = js;
            if (!phase.empty()) {
                record.pop_back();
                record += ",\"loading\":\"" + phase + "\"}";
            }
            if (graph_stats) {
                record.pop_back();
                record += ",\"graphs\":" + graph_stats() + "}";
            }
            if (cache_stats && net.events) {
                record.pop_back();
                record += ",\"caches\":" + cache_stats() + "}";
            }
            if (wddm_stats && net.events) {
                const string w = wddm_stats();
                if (!w.empty()) {
                    record.pop_back();
                    record += ",\"wddm\":" + w + "}";
                }
            }

            net.send(F_STATS, record.data(), record.size());
            if (trace && n_steps) {
                fprintf(trace, "#stats %s\n", js);
                fflush(trace);
            }

            if (t - t_print > 2000000000ull && n_steps) {
                printf("%s\n", js);
                t_print = t;
            }

            t_stat = t;
            n_steps = n_tok = n_gen = n_pre = n_gc = n_cg = n_draft = n_accept = 0;
            sum_step = sum_gc = sum_cg = 0;
        }
    }

    // the steps finished within ms (or since the last call); the telemetry tick first, off the path from a finished step
    // to the next launch
    deque<Step*> wait(int ms) {
        deque<Step*> done;
        tick();

        {
            unique_lock l(g_inbox.mu);
            g_inbox.cv.wait_for(l, std::chrono::milliseconds(ms), [&] { return !g_inbox.done.empty() || g_inbox.poke; });
            g_inbox.poke = false;
            done.swap(g_inbox.done);
        }
        return done;
    }

    // blocking: the one step in flight
    Step* wait_for(Step* s) {
        for (;;)
            for (Step* d : wait(2))
                if (d == s)
                    return s;
    }

    // blocking: f on a thread of its own while the telemetry goes on (a long startup phase, no step in flight)
    void during(const function<void()>& f) {
        atomic<bool> done{ false };
        thread t([&, tag = heap::current] {
            heap::Scope scope(tag);
            f();
            done = true;
            g_inbox.wake();
        });
        while (!done)
            wait(5);
        t.join();
    }

    // a finished step's spans, hop latencies (producer end -> consumer start over completion edges), event recycling;
    // returns its end
    uint64_t account(Step* s) {
        uint64_t te = 0;
        for (auto& j : s->jobs) {
            te = std::max(te, j->t_end);
            for (Job* d : j->deps) {
                if (j->lane == d->lane)
                    continue;

                const double us = ((double)j->t_start - (double)d->t_end) / 1e3;
                auto in = [&](Lane* l) {
                    auto* c = dynamic_cast<CpuLane*>(l);
                    return c && c->pool == pool;
                };

                if (in(j->lane)) {
                    sum_gc += us;
                    n_gc++;
                } else if (in(d->lane)) {
                    sum_cg += us;
                    n_cg++;
                }
            }
        }

        if (s->wave >= 0) {
            g_tel.emit({ s->t0, te, s->id, (uint32_t)s->tokens, (uint16_t)(wrow + s->wave), K_STEP, (uint8_t)s->wave, -1, 1 });
            n_steps++;
            n_tok += s->tokens;
            n_pre += s->prefill;
            sum_step += (te - s->t0) / 1e6;
        }

        for (auto& j : s->jobs)
            if (j->lane->device >= 0)
                ((GpuLane*)j->lane)->retire(j.get());
        return te;
    }

    // a promotion plan done: per GPU a mark when its slot map was patched, with that GPU's swaps
    void promoted(Step* s) {
        if (g_tel.xrow < 0)
            return;

        for (auto& j : s->jobs) {
            if (j->kind != K_LOAD || j->lane->device < 0)
                continue;

            uint32_t n = 0;
            for (auto& u : s->jobs)
                n += u->kind == K_COPY && u->lane == j->lane && u->stream == 1;
            g_tel.emit({ j->t_end, j->t_end, s->id, n, (uint16_t)(g_tel.xrow + 1), K_LOAD, 0, -1, 0 });
        }
    }

    // a step's span opens in its wave's row
    void open_span(Step* s) {
        g_tel.emit({ s->t0, s->t0, s->id, (uint32_t)s->tokens, (uint16_t)(wrow + s->wave), K_STEP, (uint8_t)s->wave, -1, 2 });
    }
};

// the dense weights from their files to the GPUs, through the pinned ring
static void load_weights(TensorCache& tc, Spaces& spaces, Lane* io, vector<GpuLane*>& gpu, vector<uint8_t*>& ring, Pump& pump,
                         uint32_t id) {
    size_t total = 0;
    for (auto& e : tc.ents)
        total += e.bytes;
    printf("loading %zu dense tensors, %.2f GiB\n", tc.ents.size(), total / 1073741824.0);
    Step* s = tc.plan_load(io, gpu, ring, id);
    submit(s);
    pump.wait_for(s);
    const double sec = (pump.account(s) - s->t0) / 1e9;
    delete s;
    const int bad = tc.verify();
    printf("loaded %.2f GiB in %.2f s (%.2f GB/s), verify %s\n", total / 1073741824.0, sec, total / sec / 1e9, bad ? "FAILED" : "ok");
    string m = spaces.json();
    pump.note(F_MEM, m);
}

// a request from the front end (F_SUBMIT)
struct Request {
    uint32_t id, max_new, top_k, seed;
    float temp, top_p;
    vector<int> stop, tok;   // stop tokens, the prompt

    // its images: each in place of its pad tokens from p0, nx x ny tokens of 2 x 2 patches, w x h RGB pixels
    struct Image {
        int p0, nx, ny, w, h;
        vector<uint8_t> rgb;
        uint64_t hash = 0;
    };

    vector<Image> imgs;
    vector<int> keep;   // cache points: prompt positions to snapshot at
    int min_new = 0;    // no stop token among this many first tokens
    qfn::Sampling sampling;
    vector<pair<int, float>> bias;
    int think = -1, think_end = -1;   // a reasoning budget (qfn::Seq)
    vector<int> close, partial;
    uint64_t client = 0;
};

// --mode serve with an image model alone: one GPU lane, and the conductor's loop without sequences
static int serve_images(Config& cfg, img::Model& m, const string& image_json, const string& loras, size_t available, const string& trace) {
    Spaces spaces;
    Space* vram = spaces.add(gpu_name(0) + " image", 0, m.bytes());
    Space* host = spaces.add("image host", -1, m.host_bytes());
    m.lora_host = spaces.add("image LoRAs", -1, 0);

    Net net;
    Pump pump(net);
    pump.crow = g_tel.add_row("conductor", "host");
    GpuLane lane(0, 0, [](GpuLane&) { cu_init(); });
    CpuLane io(1, "IO", 1);
    img::Imager imager{ m, &lane, &io, net };
    imager.loras(loras);
    auto settings = [&] {
        lane.poll_max_us = cfg.i("poll_max_us");
        lane.poll_spin_us = cfg.i("poll_spin_us");
    };
    settings();
    name_thread("conductor");
    if (!trace.empty())
        pump.trace_open(trace);
    WddmBudget wddm;
    wddm.init(1);
    pump.wddm_stats = [&] { return wddm.json(); };

    mutex mu;   // guards the next five, written by the link's reader thread
    vector<shared_ptr<img::Task>> requests;
    vector<pair<uint64_t, uint32_t>> cancels;
    vector<string> sets, lora_sets;
    string cfg_json = cfg.json();
    atomic<bool> heap_req{ false };
    net.on_msg = [&](uint16_t ty, string p) {
        heap_req = heap_req || ty == F_HEAP;
        lock_guard l(mu);
        if (ty == F_IMAGE) {
            if (auto t = img::request(p, net.client))
                requests.push_back(std::move(t));
        } else if (ty == F_CANCEL && p.size() >= 4) {
            cancels.push_back({ net.client, *(const uint32_t*)p.data() });
        } else if (ty == F_SET) {
            sets.push_back(p);
        } else if (ty == F_LORAS) {
            lora_sets.push_back(p);
        }

        g_inbox.wake();
    };

    net.on_disconnect = [] { g_inbox.wake(); };
    const string hello = hello_json("serve", ",\"slots\":0,\"gpus\":0,\"model\":\"\"" + image_json + ",\"memory\":{\"kind\":\"image\",\"devices\":[" +
                                                 device_json(0, available) + "],\"expert_bytes\":0,\"ngram_bytes\":0,\"layer_experts\":0}");
    net.hello = [&] {
        lock_guard l(mu);
        const string mem = spaces.json();
        return frame(F_HELLO, hello.data(), hello.size()) + frame(F_MEM, mem.data(), mem.size()) + frame(F_CONFIG, cfg_json.data(), cfg_json.size());
    };
    if (!net.start(cfg.s("ipc"))) {
        fprintf(stderr, "cannot open the front end's session %s\n", cfg.s("ipc").c_str());
        return 1;
    }

    const uint64_t t0 = now_ns();
    pump.phase = "reading the image model";
    pump.during([&] { m.place(vram, host); });
    printf("flashbang serve: the image model alone, loaded in %.2f s\n", (now_ns() - t0) / 1e9);
    pump.note(F_MEM, spaces.json());
    pump.phase.clear();

    uint32_t next_id = 0;
    for (;;) {
        if (heap_req.exchange(false)) {
            const string js = heap::snapshot();
            net.send(F_HEAP, js.data(), js.size());
        }

        vector<string> changes;
        {
            lock_guard l(mu);
            for (auto& t : requests)
                imager.add(std::move(t));
            for (auto& [client, id] : cancels)
                imager.cancel(client, id);
            for (string& list : lora_sets)
                imager.loras(std::move(list));
            requests.clear();
            cancels.clear();
            lora_sets.clear();
            changes.swap(sets);
        }

        for (auto& js : changes) {
            bool changed = false;
            for (auto& [k, v] : parse_flat_json(js)) {
                Setting* p = cfg.find(k);
                const string old = p ? p->val : "";
                changed |= p && cfg.set(k, v, "ui") && p->val != old;
            }

            if (changed) {
                cfg.pending(true);
                cfg.save();
                settings();
            }
            cfg.applied++;
            const string j = cfg.json();
            lock_guard l(mu);
            cfg_json = j;
            net.send(F_CONFIG, j.data(), j.size());
        }

        imager.start(next_id);
        imager.flush();
        pump.active = imager.step != nullptr;
        for (Step* s : pump.wait(2)) {
            if (imager.done(pump.account(s)))
                pump.note(F_MEM, spaces.json());
            delete s;
        }
    }
}

// the registered model a loaded manifest holds (model/models.h): its architecture by its tensors, then its width and layers
static const ModelInfo* identify(const fbr::Model& m) {
    const fbr::Tensor* embd = m.find("token_embd.weight");
    if (!embd)
        return nullptr;

    const int width = (int)embd->ne[0];
    if (m.hp.count("mistral5n.block_count"))
        return find_model(Arch::M5N, width, (int)m.hpi("mistral5n.block_count"));

    if (m.hp.count("glm5-next.block_count"))   // (its first layers' FFN is dense)
        return find_model(Arch::GLM, width, (int)m.hpi("glm5-next.block_count"));

    if (m.find("blk.0.ffn_down.weight")) {
        const int layers =
            (int)(m.hpi("qwen35.block_count") - (m.hp.count("qwen35.nextn_predict_layers") ? m.hpi("qwen35.nextn_predict_layers") : 0));
        return find_model(Arch::DENSE, width, layers);
    }

    if (m.find("blk.0.attn_q_a.weight"))
        return find_model(Arch::DSF, width, (int)m.hpi("deepseek41.block_count"));

    if (m.hp.count("inkling2_loop.block_count"))
        return find_model(Arch::INK, width, (int)m.hpi("inkling2_loop.block_count"));

    if (m.find("blk.0.ffn_gate_exps.weight"))
        return find_model(Arch::QFN, width,
                          (int)(m.hpi("qwen4exp.block_count") -
                                (m.hp.count("qwen4exp.nextn_predict_layers") ? m.hpi("qwen4exp.nextn_predict_layers") : 0)));

    return nullptr;
}

// a package named without a folder and not in the working directory: in FLASHBANG_MODEL_PATH, else
// .cache/flashbang/models in the user's home folder (the front end's default; it passes full paths)
static string model_path(const string& model) {
    namespace fs = std::filesystem;
    if (model.empty() || fs::exists(model) || fs::path(model).has_parent_path())
        return model;
#ifdef _WIN32
    const char* home = getenv("USERPROFILE");
#else
    const char* home = getenv("HOME");
#endif
    const char* env = getenv("FLASHBANG_MODEL_PATH");
    const fs::path dir = env && *env ? fs::path(env) : fs::path(home ? home : "") / ".cache" / "flashbang" / "models";
    return (dir / model).string();
}

// of the first n devices the one with the most SMs
static int most_sms(int n) {
    int best = 0, most = 0;
    for (int d = 0; d < n; d++) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d);
        if (v > most)
            most = v, best = d;
    }
    return best;
}

// a golden case: a line of golden.txt, "<prompt tokens> <golden tokens> <their ids ...>"
struct Golden {
    int np, ng;
    vector<int> ids;
};

static vector<Golden> read_goldens(const string& path) {
    vector<Golden> r;
    std::ifstream in(path);
    for (string line; std::getline(in, line);) {
        std::istringstream ss(line);
        Golden g;
        if (!(ss >> g.np >> g.ng))
            continue;

        g.ids.resize(g.np + g.ng);
        for (auto& v : g.ids)
            ss >> v;
        r.push_back(std::move(g));
    }

    return r;
}

// The startup GEMV benchmark on each GPU, over the qkv weights of up to 12 GDN layers (~130 MB, more than any L2; DSF:
// the q_b weights, ~350 MB): ms per weight matrix at 4 rows (the GEMV or the MMA, as the engine picks)
static void bench_gemv(TensorCache& tc, int ndev, vector<double>& gemv_ms, string name = "attn_qkv") {
    if (name == "attn_qkv" && !tc.model.find("blk.0.attn_qkv.weight"))
        name = "attn_qkv_gate";   // fused with the output gate's (llama.cpp's)
    // of one format: the first layer's (a Q4_K_M file mixes q4_K and q6_K layers), or with fewer than 12 layers of it
    // the most common (a mixed-precision file varies it more)
    map<int, vector<const fbr::Tensor*>> by;
    for (int l = 0;; l++) {
        if (name.rfind("attn_qkv", 0) == 0 && l % 4 == 3)
            continue;   // an attention layer

        const fbr::Tensor* q = tc.model.find("blk." + to_string(l) + "." + name + ".weight");
        if (!q)
            break;

        by[q->type].push_back(q);
    }

    vector<const fbr::Tensor*> ts = by[tc.model.get("blk.0." + name + ".weight").type];
    if (ts.size() < 12)
        ts = std::max_element(by.begin(), by.end(), [](auto& x, auto& y) { return x.second.size() < y.second.size(); })->second;
    ts.resize(std::min<size_t>(ts.size(), 12));

    const fbr::Tensor& t = *ts[0];
    const int K = (int)t.ne[0], N = (int)t.ne[1], M = 4;
    for (int d = 0; d < ndev; d++) {
        CK(cudaSetDevice(d));
        cu_init();
        vector<uint8_t*> w(ts.size());
        float *x, *c;
        CuAct a{};
        for (size_t i = 0; i < ts.size(); i++) {
            vector<uint8_t> h(ts[i]->size);
            ts[i]->read(0, h.size(), h.data());
            CK(cudaMalloc((void**)&w[i], ts[i]->size + 256));
            CK(cudaMemcpy(w[i], h.data(), ts[i]->size, cudaMemcpyHostToDevice));
        }

        CK(cudaMalloc((void**)&x, M * K * 4));
        CK(cudaMalloc((void**)&c, M * N * 4));
        CK(cudaMalloc((void**)&a.q, M * K));
        CK(cudaMalloc((void**)&a.s, M * K / 8));
        CK(cudaMalloc((void**)&a.m, M * K / 4));
        CK(cudaMemset(x, 0, M * K * 4));
        cu_quant(t.type, x, M, K, a);

        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        auto best = [&](int m, CuPath how) {   // the best of 3 (the display GPU has other work)
            for (size_t i = 0; i < ts.size(); i++)
                cu_gemm(t.type, w[i], t.nb1(), a, c, m, N, K, how);
            double b = 1e9;
            for (int trial = 0; trial < 3; trial++) {
                CK(cudaEventRecord(e0, cudaStreamPerThread));
                for (int r = 0; r < 5; r++)
                    for (size_t i = 0; i < ts.size(); i++)
                        cu_gemm(t.type, w[i], t.nb1(), a, c, m, N, K, how);
                CK(cudaEventRecord(e1, cudaStreamPerThread));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                b = std::min(b, ms / (5.0 * ts.size()));
            }

            return b;
        };

        gemv_ms[d] = best(4, CU_AUTO);

        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        for (uint8_t* p : w)
            CK(cudaFree(p));
        for (void* p : { (void*)x, (void*)c, (void*)a.q, (void*)a.s, (void*)a.m })
            CK(cudaFree(p));
    }
}

int main(int argc, char** argv) {
    heap::Scope heap_scope(heap::Runtime);
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 3 && string(argv[1]) == "--mode" && string(argv[2]) == "models") {   // the front end's model list
        printf("%s\n", models_json().c_str());
        return 0;
    }

    for (int i = 0; i < 65536; i++)
        fb::g_f16[i] = fbm::f16_soft((uint16_t)i);
    cpug::g_reg.init();
    if (fb::detect_cpu().feats & fb::F_AVX2)
        g_glue = glue_avx2();

    // ---- the command line: the mode's own options, and the settings (the file, then --<setting> <value>)
    string mode = "serve";
    string golden;       // test, bench: the golden cases
    string trace_path;   // --trace
    string image;        // vision: an image (int32 w, h, then RGB bytes); image: a request
    bool incr = false;   // test: prefill, then a decode step per golden token
    int batch = 1;       // test: cases at once
    KbenchArgs ka;
    int streams = 8;          // bench: sequences
    qfn::Sampling bench_smp;  // bench: its requests' sampling (greedy; --temp, --top-k, --top-p, seeded by request id)
    int bench_tokens = 128;   // bench: tokens generated each
    int prompt_len = 0;       // bench: prompts of golden tokens this long (0: the golden prompts)
    string prompts_path;      // bench: prompts, a line of token ids each
    string late_path;         // bench: a prompt that arrives during the measured pass
    double late_at = 10;      // bench: its arrival, seconds into the measured pass
    string set_json;          // settings: changes from the UI, {"key":"value", ...}
    auto list = [](const string& v) {
        vector<int> r;
        std::stringstream ss(v);
        for (string x; std::getline(ss, x, ',');)
            r.push_back(atoi(x.c_str()));
        return r;
    };

    Config cfg;
    for (int i = 1; i + 1 < argc; i += 2) {
        const string a = argv[i];
        if (a == "--config")
            cfg.path = argv[i + 1];
    }

    if (cfg.path.empty()) {   // next to rt/: <repository>/flashbang.yaml
        string e = exe_path();
        for (int k = 0; k < 2; k++) {
            const size_t q = e.find_last_of("/\\");
            e = q == string::npos ? "." : e.substr(0, q);
        }

        cfg.path = e + "/flashbang.yaml";
    }

    const bool had_file = std::ifstream(cfg.path).good();
    cfg.load();
    for (int i = 1; i + 1 < argc; i += 2) {
        string a = argv[i], v = argv[i + 1];
        if (a.rfind("--", 0) == 0 && cfg.find(a.substr(2)))
            cfg.set(a.substr(2), v, "cli");
        else if (a == "--mode")
            mode = v;
        else if (a == "--golden")
            golden = v;
        else if (a == "--incr")
            incr = v == "1";
        else if (a == "--batch")
            batch = atoi(v.c_str());
        else if (a == "--trace")
            trace_path = v;
        else if (a == "--image")
            image = v;
        else if (a == "--op")
            ka.ops = v;
        else if (a == "--T")
            ka.T = list(v);
        else if (a == "--reps")
            ka.reps = atoi(v.c_str());
        else if (a == "--pos")
            ka.pos = atoi(v.c_str());
        else if (a == "--json")
            ka.json = v;
        else if (a == "--graph")
            ka.graph = atoi(v.c_str());
        else if (a == "--cold")
            ka.cold = atoi(v.c_str());
        else if (a == "--temp")
            bench_smp.temp = (float)atof(v.c_str());
        else if (a == "--top-k")
            bench_smp.top_k = atoi(v.c_str());
        else if (a == "--top-p")
            bench_smp.top_p = (float)atof(v.c_str());
        else if (a == "--streams")
            streams = atoi(v.c_str());
        else if (a == "--gen")
            bench_tokens = atoi(v.c_str());
        else if (a == "--prompt-len")
            prompt_len = atoi(v.c_str());
        else if (a == "--prompts")
            prompts_path = v;
        else if (a == "--late")
            late_path = v;
        else if (a == "--late-at")
            late_at = atof(v.c_str());
        else if (a == "--set")
            set_json = v;
        else if (a != "--config")
            fprintf(stderr, "unknown option %s\n", a.c_str());
    }

    if (golden.empty() && (mode == "test" || (mode == "bench" && prompts_path.empty()))) {
        fprintf(stderr, "--mode %s needs --golden <file> (bench: or --prompts <file>)\n", mode.c_str());
        return 1;
    }

    // the model's section of the file, by its package's name, <stem>-<quant>.flashbang.zip (identify() checks the model
    // once it is open)
    const string package = cfg.s("model").substr(cfg.s("model").find_last_of("/\\") + 1);
    for (const ModelInfo* m : kModels)
        if (package.rfind(string(m->stem) + "-", 0) == 0 && package.ends_with(".flashbang.zip")) {
            cfg.model_defaults(m->defaults);
            cfg.use_model(m->id);
        }
    if (!had_file)
        cfg.save();
    if (mode == "settings") {   // while no engine runs: --set's changes saved as the UI's, then the settings as JSON
        for (auto& [k, v] : parse_flat_json(set_json)) {
            Setting* p = cfg.find(k);
            const string old = p ? p->val : "";
            if (p && cfg.set(k, v, "ui") && p->val != old)
                cfg.restart.push_back(p->key);   // every change waits for the engine to start
        }

        if (!cfg.restart.empty())
            cfg.save();
        printf("%s\n", cfg.json().c_str());
        return 0;
    }

    string own;   // the section's settings in force
    for (auto& [k, v] : cfg.per[cfg.model])
        if (cfg.find(k)->src == "model")
            own += (own.empty() ? "" : ", ") + k + " " + v;
    printf("settings: %s%s%s\n", cfg.path.c_str(), had_file ? "" : " (written with the defaults)",
           own.empty() ? "" : ("; " + cfg.model + ": " + own).c_str());

    cfg.started();
    bool auto_context = cfg.i("context") <= 0 && mode != "kbench";
    if (cfg.i("context") > 0)
        context_tokens = cfg.i("context");
    yarn_factor = strtof(cfg.s("yarn_factor").c_str(), nullptr);
    yarn_original = cfg.i("yarn_original");
    if (context_tokens < 1 || context_tokens > KP * KPS || !std::isfinite(yarn_factor) || yarn_factor < 1 || yarn_original < 1) {
        fprintf(stderr, "invalid context or YaRN settings\n");
        return 1;
    }

    int waves = cfg.i("waves");
    int workers = cfg.i("workers");
    int slots = cfg.i("slots");
    int graph_max = cfg.i("graphs");
    int prefill_budget = cfg.i("prefill_budget");
    int prefill_workers = cfg.i("prefill_workers"), pool_cap = 0;   // the CPU workers for prompt work, and those in force
    int prefill_kernels = cfg.i("prefill_kernels");                 // a prompt's kernels in flight on a GPU

    // the GPUs, set for CUDA before it starts, in stage order (gperm[d]: device d's GPU number): the gpus setting's, else those
    // that suit, head_gpu last. A CUDA_VISIBLE_DEVICES in the environment is the list the numbers count in
    const vector<Gpu> machine = list_gpus();
    vector<int> gperm = cfg.list("gpus");
    vector<string> ids;
    const char* visible = getenv("CUDA_VISIBLE_DEVICES");
    std::stringstream vs(visible ? visible : "");
    for (string x; std::getline(vs, x, ',');)
        ids.push_back(x);
    if (ids.empty())
        for (size_t i = 0; i < machine.size(); i++)
            ids.push_back(to_string(i));
    auto gpu_info = [&](int g) {   // (a UUID in CUDA_VISIBLE_DEVICES: unknown)
        const int i = g < (int)ids.size() && ids[g].find_first_not_of("0123456789") == string::npos ? atoi(ids[g].c_str()) : -1;
        return i >= 0 && i < (int)machine.size() ? machine[i] : Gpu{};
    };
    if (gperm.empty()) {
        size_t most = 0;
        for (auto& g : machine)
            most = std::max(most, g.cc >= 806 ? g.total : 0);
        for (int i = 0; i < (int)ids.size(); i++)
            if (visible || (gpu_info(i).cc >= 806 && gpu_info(i).total >= most / 3))
                gperm.push_back(i);
    }

    const bool images = !cfg.s("image_model").empty() && (mode == "serve" || mode == "image" || mode == "dream");
    const bool alone = images && (mode != "serve" || cfg.s("model") == "none");   // no language model: only the image model's GPU
    int extra = 0;   // the devices after the language model's, up to the image model's
    if (!ids.empty()) {
        std::erase_if(gperm, [&](int g) {
            const bool none = g < 0 || g >= (int)ids.size();
            if (none)
                printf("gpus: there is no GPU%d\n", g);
            return none;
        });
        if (gperm.empty()) {
            fprintf(stderr, "no GPU to run on: the kernels need compute capability 8.6 or later (GeForce RTX 30 series)\n");
            return 1;
        }

        if (auto it = std::find(gperm.begin(), gperm.end(), cfg.i("head_gpu")); it != gperm.end())
            std::rotate(it, it + 1, gperm.end());
        if (const int g = cfg.i("image_gpu"); images && g >= 0 && g < (int)ids.size() && std::find(gperm.begin(), gperm.end(), g) == gperm.end()) {
            gperm.push_back(g);
            extra = 1;
        }
        if (alone) {
            auto at = std::find(gperm.begin(), gperm.end(), cfg.i("image_gpu"));
            if (at == gperm.end())
                at = std::max_element(gperm.begin(), gperm.end(), [&](int a, int b) { return gpu_info(a).cores < gpu_info(b).cores; });
            gperm = { *at };
            extra = 0;
        }

        string order;
        for (int g : gperm)
            order += (order.empty() ? "" : ",") + ids[g];
#ifdef _WIN32
        if (!visible)
            _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        _putenv_s("CUDA_VISIBLE_DEVICES", order.c_str());
#else
        if (!visible)
            setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
        setenv("CUDA_VISIBLE_DEVICES", order.c_str(), 1);
#endif
        printf("GPUs: %s of %zu%s\n", order.c_str(), machine.size(), cfg.s("gpus").empty() ? " (auto)" : "");
    }

    auto by_gpu = [&](vector<int> v) {   // a per-GPU list (by GPU number) in device order
        if (gperm.empty() || v.empty())
            return v;
        vector<int> r;
        for (int g : gperm)
            r.push_back(v[std::min(g, (int)v.size() - 1)]);
        return r;
    };

    // ---- CPU workers: pinned modes use the last hyperthread of each selected core
    CpuList wcpus = cfg.s("worker_affinity") == "core" ? core_cpus() : CpuList{};
    const int cores = wcpus.empty() ? std::max(1, (int)thread::hardware_concurrency()) : (int)wcpus.size();
    if (workers <= 0)
        workers = workers < 0 ? std::max(1, cores / 2) : cores;
    if (!wcpus.empty() && workers < (int)wcpus.size()) {
        CpuList selected;
        for (int i = 0; i < workers; i++)
            selected.push_back(wcpus[i * wcpus.size() / workers]);
        wcpus = std::move(selected);
    }

    if (!wcpus.empty()) {   // the other engine threads on the CPUs the workers leave (without SMT only CPU 0: then anywhere)
        auto f = free_cpus(wcpus);
        if (f.size() >= 4)
            g_free_cpus = f;
    }

    // CPU domains (cpu_domains): those workers grouped by NUMA node or L3 cache; each layer's CPU experts are dealt over
    // them by expert number. Not pinned: one domain
    vector<CpuList> dcpus;   // per domain: its workers' CPUs
    for (auto& dm : wcpus.empty() ? vector<CpuList>{} : cpu_domains(cfg.s("cpu_domains"))) {
        CpuList v;
        for (auto c : wcpus)
            if (std::find(dm.begin(), dm.end(), c) != dm.end())
                v.push_back(c);
        if (!v.empty())
            dcpus.push_back(v);
    }

    if (dcpus.empty())
        dcpus.push_back(wcpus);
    vector<int> dworkers;
    size_t assigned = 0;
    int previous = 0;
    for (auto& v : dcpus) {
        assigned += v.size();
        const int end = wcpus.empty() ? workers : (int)(workers * assigned / wcpus.size());
        dworkers.push_back(end - previous);
        previous = end;
    }

    // ---- memory and formats
    string manifest = model_path(cfg.s("model")), stats = cfg.s("stats");
    const bool direct = cfg.b("direct_io");
    size_t ram_avail = 0, ram_total = 0;
    host_memory(ram_avail, ram_total);
    auto ngram_mib = [&] {   // -1: 1/32 of RAM, 512 to 4096
        const int v = cfg.i("ngram_dram_mib");
        return v >= 0 ? v : (int)std::clamp<size_t>(ram_total >> 25, 512, 4096);
    };
    auto snapshot_mib = [&] {   // -1: 1/16 of RAM, 1024 to 16384
        const int v = cfg.i("kv_dram_mib");
        return v >= 0 ? v : (int)std::clamp<size_t>(ram_total >> 24, 1024, 16384);
    };
    vector<int> reserve_mib, expert_mib, vram_limit;   // per GPU (the last value for the rest)
    auto mem_settings = [&] {
        reserve_mib = by_gpu(cfg.list("reserve_mib"));
        expert_mib = by_gpu(cfg.list("expert_mib"));
        vram_limit = by_gpu(cfg.list("vram_limit_mib"));
    };

    mem_settings();
    int kvt = KV_F16;   // (kv_format, below, once the model is known)
    int sfmt = cfg.choice("state_format");

    int ndev = 0, drv = 0;
    if (const cudaError_t e = cudaGetDeviceCount(&ndev); e != cudaSuccess) {
        fprintf(stderr, "CUDA %s\n", cudaGetErrorString(e));
        cudaDriverGetVersion(&drv);
        if (drv < CUDART_VERSION)   // (a driver for CUDA 12.0 or later may run this one, but did not)
            fprintf(stderr, "the NVIDIA driver supports CUDA %d.%d, the engine is built with CUDA %d.%d: update the driver (575 or newer)\n",
                    drv / 1000, drv % 1000 / 10, CUDART_VERSION / 1000, CUDART_VERSION % 1000 / 10);
        return 1;
    }
    if (ndev == 0) {
        fprintf(stderr, "no CUDA device\n");
        return 1;
    }

    for (int d = (int)gperm.size(); d < ndev; d++)   // (no NVML: CUDA's list as it is)
        gperm.push_back(d);
    g_gpus = gperm;
    ndev = std::min(ndev, (int)gperm.size()) - extra;

    // ---- the image model: beside the language model, or alone (RUNTIME.md 2.8)
    const ImageInfo* image_info = nullptr;
    unique_ptr<img::Model> image_model;
    img::Dreaming* dreamer = nullptr;   // it, when it paints the language model's state (Residual view, dream_map)
    size_t image_bytes = 0, image_ram = 0, image_free = 0;   // its VRAM and pinned RAM; what was free on its GPU
    string image_json, image_loras;                          // for the hello; its LoRAs (rt/lora.h)
    if (images) {
        const string path = model_path(cfg.s("image_model"));
        image_model = img::open(path, direct, image_info);
        if (!image_model) {
            fprintf(stderr, "%s: not a supported image model (model/models.h)\n", path.c_str());
            return 1;
        }

        string map = cfg.s("dream_map");
        if (map.empty() && !alone) {   // the app's download, for the language model that runs
            const auto file = std::filesystem::path(path).parent_path() / ("residual-view-" + cfg.model + "-" + image_info->id + ".bin");
            map = std::filesystem::exists(file) ? file.string() : "";
        }
        if (!map.empty() && (mode == "dream" || !alone) && image_info->arch == ImageArch::FLUX3) {
            auto d = make_unique<img::Dreamer>();
            if (d->map(map) && d->load(path, direct)) {
                dreamer = d.get();
                image_model = std::move(d);
            } else {
                fprintf(stderr, "%s: not a projection for %s\n", map.c_str(), image_info->name);
            }
        }
        if ((mode == "dream" || !alone) && image_info->arch == ImageArch::MOSS) {   // no map: Qwen3.5 9B's own rows
            auto d = make_unique<moss::Dreamer>();
            if ((map.empty() || d->map(map)) && d->load(path, direct)) {
                dreamer = d.get();
                image_model = std::move(d);
            } else {
                fprintf(stderr, "%s: not a map for %s\n", map.c_str(), image_info->name);
            }
        }

        image_model->max_px = (int)(std::clamp(atof(cfg.s("image_max_mp").c_str()), 0.25, 4.0) * 1048576);
        int dev = (int)(std::find(gperm.begin(), gperm.end(), cfg.i("image_gpu")) - gperm.begin());
        if (dev >= ndev + extra)
            dev = most_sms(ndev);
        image_model->dev = dev;
        if (const string file = cfg.s("image_loras"); !file.empty()) {
            std::ifstream f(file, std::ios::binary);
            image_loras.assign(std::istreambuf_iterator<char>(f), {});
            const size_t n = image_model->lora_bytes(image_loras);
            image_model->lora_min = n == SIZE_MAX ? 0 : n;
        }

        image_bytes = image_model->bytes();
        image_ram = image_model->host_bytes();
        ram_avail -= std::min(ram_avail, image_ram + image_model->lora_min);
        size_t total;
        CK(cudaSetDevice(dev));
        CK(cudaMemGetInfo(&image_free, &total));
        CK(cudaSetDevice(0));
        image_json = ",\"image\":{\"id\":\"" + string(image_info->id) + "\",\"name\":\"" + image_info->name + "\",\"model\":\"" +
                     std::filesystem::absolute(path).generic_string() + "\",\"gpu\":" + to_string(gpu_no(dev)) + ",\"steps\":" +
                     to_string(image_info->steps) + ",\"max_pixels\":" + to_string(image_model->max_px) + ",\"max_tokens\":" +
                     to_string(image_model->max_text) + ",\"lora_room\":" + to_string(image_model->lora_room()) + "}";
        printf("image model: %s, up to %.2f megapixels, %zu MiB on GPU%d\n", image_info->name, image_model->max_px / 1048576.0, image_bytes >> 20, gpu_no(dev));
    }

    auto image_on = [&](int d) { return image_model && d == image_model->dev ? image_bytes : 0; };   // its VRAM on device d
    if (mode == "dream")
        return !image_info ? 1
               : image_info->arch == ImageArch::MOSS ? moss::dream(static_cast<moss::Model&>(*image_model), image, image_loras)
                                                     : img::dream(static_cast<flux::Model&>(*image_model), image);
    if (mode == "image")
        return image_model ? img::test(*image_model, image_info, image, image_loras) : 1;
    if (mode == "serve" && cfg.s("model") == "none") {
        if (image_model)
            return serve_images(cfg, *image_model, image_json, image_loras, image_free, trace_path);
        fprintf(stderr, "neither a model nor an image_model to load\n");
        return 1;
    }

    if (mode == "kbench") {   // fast startup: a small expert cache, one wave, two slots (for this run only)
        if (expert_mib.empty())
            expert_mib = { 2048 };
        waves = 1;
        if (slots <= 0)
            slots = 2;
    }

    if (waves <= 0)
        waves = 2 * ndev;   // two per pipeline stage (one GPU: more waves only cost experts)

    // ---- the model: a dense one (llama.cpp's qwen35, rt/dense.h) or QFN 3.8 (rt/qfn.h, experts and all)
    TensorCache tc;
#ifndef _WIN32
    {   // a file per tensor, kept open
        rlimit r;
        getrlimit(RLIMIT_NOFILE, &r);
        r.rlim_cur = r.rlim_max;
        setrlimit(RLIMIT_NOFILE, &r);
    }
#endif
    if (!tc.model.load(manifest, false, direct)) {
        fprintf(stderr, "cannot open %s\n", manifest.c_str());
        return 1;
    }

    if (mode == "histograms") {   // every tensor's distribution (a big one's sampled), a JSON line each (tool/histograms.py)
        vector<const fbr::Tensor*> ts;
        for (auto& [name, t] : tc.model.t)
            ts.push_back(&t);
        std::sort(ts.begin(), ts.end(), [](auto a, auto b) { return a->size > b->size; });   // the biggest first
        std::atomic<size_t> next = 0;
        mutex mu;
        vector<thread> pool;
        for (int i = 0; i < cores; i++)
            pool.emplace_back([&] {
                for (size_t k; (k = next++) < ts.size();) {
                    const string line = inspect::sample(tc.model, ts[k]->name) + "\n";
                    lock_guard lock(mu);
                    fwrite(line.data(), 1, line.size(), stdout);
                }
            });
        for (auto& p : pool)
            p.join();
        return 0;
    }

    tc.model.load_host("token_embd.weight");   // the CPU embeds: the whole table in host memory

    const ModelInfo* info = identify(tc.model);
    if (!info) {
        fprintf(stderr, "%s: not a supported model (model/models.h)\n", manifest.c_str());
        return 1;
    }

    int native = 262144;   // the model's native context
    for (auto& [k, v] : tc.model.hp)
        if (k.ends_with(".context_length"))
            native = atoi(v[0].c_str());

    // the KV format (the choices are in KV_* order): DeepSeek's, Inkling's and GLM's kernels have no FP8 KV, so e4m3 is
    // f16 there (they had written f32 elements into pages sized for e4m3, four times past them)
    auto kv_format = [&] {
        const int k = cfg.choice("kv_format");
        return (info->arch == Arch::DSF || info->arch == Arch::INK || info->arch == Arch::GLM) && k == KV_E4M3
                   ? (int)KV_F16
                   : k;
    };
    auto kv_name = [](int k) { return string(k == KV_F32 ? "f32" : k == KV_F16 ? "f16" : k == KV_BF16 ? "bf16" : "e4m3"); };
    kvt = kv_format();
    if (kvt != cfg.choice("kv_format"))
        printf("KV format: f16 (this model has no e4m3 KV kernels)\n");

    if (info->arch == Arch::GLM && cfg.i("waves") <= 0)   // as DSF's: steps in flight hide the CPU experts' legs
        waves = std::max(ndev, std::min(2 * ndev, 4));
    if (info->arch == Arch::M5N && cfg.i("waves") <= 0)   // 1 GPU uses 1 wave to maximize resident experts; multi-GPU pipelines
        waves = ndev == 1 ? 1 : std::max(ndev, std::min(2 * ndev, 4));
    if (info->arch == Arch::DSF) {
        if (ndev > 8) {   // its stages may only start at layers 8, 14, 20, 24, 28, 32 and 36 (DsfArch::cut_ok)
            printf("gpus: DSF runs on 8 of %d GPUs (a stage starts where its layers read no earlier picks)\n", ndev);
            ndev = 8;
            extra = image_model ? std::max(0, image_model->dev + 1 - ndev) : 0;
        }
        if (cfg.i("waves") <= 0)   // about four steps hide the CPU experts' legs; more cost experts (each wave's workspaces)
            waves = std::max(ndev, std::min(2 * ndev, 4));
    }
    if (info->arch == Arch::INK && cfg.i("waves") <= 0)
        waves = ndev;   // one per GPU: every expert resident, no CPU legs to hide

    if (cfg.model != info->id)
        printf("settings: %s is not named as %s's packages (%s-<quant>.flashbang.zip), so its section of the file does not apply%s\n",
               package.c_str(), info->id, info->stem, cfg.model.empty() ? "" : (" (" + cfg.model + "'s does)").c_str());
    // the rest is the same code for every model: the expert models' own parts come from their arch (QfnArch, DsfArch)
    auto run = [&](auto arch) -> int {
    using A = decltype(arch);
    const bool dense = info->arch == Arch::DENSE;
    if (A::glm || A::m5n) {   // its longer prompt steps (their workspaces too) where the GPUs hold the whole model or stream M5N experts
        size_t need = 0, have = 0;
        for (auto& [name, t] : tc.model.t)
            need += t.size;
        for (int d = 0; d < ndev; d++)
            have += gpu_info(gperm[d]).total;
        const int n = cfg.i("step_tokens");
        const int auto_t = A::m5n ? MTX : need * 1.2 < have ? 1024 : MT;
        step_tokens = std::clamp(n > 0 ? n : auto_t, MT, MTX);
        step_rows = A::m5n ? MS : step_tokens > MT ? MSX : MS;
    }
    cu_fp4_parts = std::clamp(cfg.i("fp4_parts"), 0, 2);
    const int TMAX = A::glm || A::m5n ? step_tokens : qfn::TMAX, LMAX = A::glm || A::m5n ? step_rows : qfn::LMAX;   // tokens, logit rows a step
    // what K_QSA's jobs are, as the UI names them: QFN's QSA mixers, the other models' attention, Inkling's layer visits
    kKindNames[K_QSA] = A::qfn && !dense ? "qsa" : A::ink ? "layer" : "attention";
    if (dense)
        dn::shape(info->shape);
    printf("model: %s, %d layers of %d\n", info->name, info->shape.layers, info->shape.width);
    if ((dense || !A::qfn) && mode == "kbench") {
        fprintf(stderr, "%s: QFN only\n", mode.c_str());
        return 1;
    }

    if (dense && cfg.i("waves") <= 0)
        waves = ndev;   // one per GPU: bigger batches per weight read (no CPU experts to hide)

    // the abliteration's edits of what the layers write (a few MB, each with its layer), applied while abliterated is on
    const bool has_edits = mode != "kbench" && tc.model.load(fbr::model_part(manifest, "abliterated"), false, direct);
    abliterated = has_edits && cfg.b("abliterated");
    printf("abliteration: %s\n", !has_edits ? "none in the package" : abliterated ? "on" : "off");

    // the MTP draft layer: its tensors join the model's (on the last GPU, beside the head)
    bool has_mtp = false;
    vector<int> dvoc;   // its draft head's token subset
    if ((A::dsf || A::ink) && cfg.b("mtp")) {   // DSpark drafters (DeepSeek's, Inkling's): their dense weights on the last GPU
        const string mp = fbr::model_part(manifest, "mtp");
        has_mtp = tc.model.load(mp, false, direct) && tc.model.hp.count("dflash.target_layers");
        printf("DSpark: %s\n", has_mtp ? mp.c_str() : ("no manifest at " + mp + ", drafts off").c_str());
    }
    // the DFlash2 drafter (dfl::Flash, A3B, D27): its manifest joins the model's (on the last GPU, beside the
    // head), in place of the MTP layer; its shape must be the one rt/dflash.cu's kernels are for
    bool has_df = false;
    const bool dream35 = info == &qwen4_35b && dreamer && cfg.b("dream");   // Residual view paints the 35B from the drafter's taps
    const bool want_df = cfg.b("dflash") || (cfg.s("dflash") == "auto" && (info == &qwen38_flash_next || A::glm || dream35));
    if ((A::qfn || A::glm) && cfg.b("mtp") && want_df && mode != "kbench") {
        const string dp = fbr::model_part(manifest, "dflash");
        const bool got = tc.model.load(dp, false, direct);
        auto is = [&](const char* k, int64_t v) { return tc.model.hp.count(k) && tc.model.hpi(k) == v; };
        auto fits = [&]<class S>(S) {
            return (dense ? dn::D : A::D) == S::D && is("dflash2.width", S::D) && is("dflash2.heads", S::NH) && is("dflash2.kv_heads", S::NKV) &&
                   is("dflash2.ffn", S::FF) && (tc.model.hp.count("dflash2.causal") ? tc.model.hpi("dflash2.causal") : 1) == (int)S::CAUSAL;
        };
        has_df = got && (dense ? fits(dfl::D27{}) : A::glm ? fits(dfl::Glm{}) : fits(dfl::Flash{}) || fits(dfl::A3B{})) && is("dflash2.layers", dfl::NL) &&
                 is("dflash2.head_dim", dfl::HD) && is("dflash2.block_size", dfl::BS) && is("dflash2.window", dfl::WIN) && is("dflash2.conv_kernel", 2) &&
                 is("dflash2.conv_group", dfl::CG) && is("dflash2.selector_rank", dfl::RANK) && is("dflash2.selector_top_k", dfl::TOPK) &&
                 is("dflash2.vocab", dense ? dn::NV : A::NV) && tc.model.hp["dflash2.target_layers"].size() == dfl::NT;
        const string out = !has_df ? "dflash." : dense ? "blk." + to_string(dn::NL) + "." : "";
        if (got && !out.empty())   // not this drafter, or a dense model's MTP layer beside it: its tensors leave the model
            for (auto it = tc.model.t.begin(); it != tc.model.t.end();)
                it = it->first.rfind(out, 0) == 0 ? tc.model.t.erase(it) : std::next(it);
        printf("DFlash2: %s\n", has_df ? dp.c_str() : got ? "not a drafter for this model, MTP instead" : ("no manifest at " + dp + ", MTP instead").c_str());
    }
    if (dreamer) {
        // a dense model's last layer, else the taps; M5N's head's read before its norm (rt/m5n.h mix)
        g_mind.ready = A::m5n ? g_mind.K == A::D : A::qfn && (dense ? g_mind.K == dn::D : has_df && g_mind.K == dfl::NT * A::D);
        if (A::m5n)   // its chat template's tokens are its first 1000, whatever the projection says
            g_mind.first = 1000, g_mind.special = A::NV;
        if (!g_mind.ready)
            printf("Residual view: the projection is for another model, or dflash is off: no pictures\n");
    }
    if (cfg.b("mtp") && mode != "kbench" && A::qfn && !has_df) {
        const string nx = "blk." + to_string(dense ? dn::NL : A::NL);
        if (dense || tc.model.find(nx + ".nextn.eh_proj.weight")) {   // the model's own nextn layer
            has_mtp = tc.model.find(nx + ".nextn.eh_proj.weight") != nullptr;
            printf("MTP: %s\n", has_mtp ? ("the model's nextn layer (" + nx + ")").c_str() : "no nextn layer, drafts off");
            if (has_mtp && !dense)
                TensorCache::nextn = nx + ".";   // its experts on the last GPU too
        } else {
            const string mp = fbr::model_part(manifest, "mtp");
            has_mtp = tc.model.load(mp, false, direct);
            printf("MTP: %s\n", has_mtp ? mp.c_str() : ("no manifest at " + mp + ", drafts off").c_str());
        }

        if (has_mtp) {
            vector<uint8_t> vocab;
            tc.model.asset("draft_vocab.bin", vocab);
            const string vp = tc.model.root + (tc.model.zip ? "#" : "/") + "draft_vocab.bin";
            if (!vocab.empty() && vocab.size() % 4 == 0) {
                dvoc.resize(vocab.size() / 4);
                memcpy(dvoc.data(), vocab.data(), vocab.size());
                while (dvoc.size() % 256)   // whole MMA tiles (and an even row stride for its stores)
                    dvoc.push_back(dvoc.back());
                printf("MTP draft head: %zu tokens from %s\n", dvoc.size(), vp.c_str());
            }
        }
    }
    if (cfg.b("mtp") && mode != "kbench" && A::m5n) {   // M5N's MTP layer: offload its 512 experts (1.71 GB) to CPU/DRAM when main experts don't all fit in VRAM
        const string mp = fbr::model_part(manifest, "mtp");
        has_mtp = tc.model.load(mp, false, direct) && tc.model.find("mtp.eh_proj.weight");
        if (has_mtp) {
            size_t tot_vram = 0;
            for (int d = 0; d < ndev; d++)
                tot_vram += gpu_info(gperm[d]).total;
            static const bool force_gpu = getenv("FB_M5N_MTP_GPU_EXPS") && atoi(getenv("FB_M5N_MTP_GPU_EXPS")) != 0;
            if (force_gpu || tot_vram >= (56ull << 30))
                TensorCache::nextn = "mtp.";   // keep MTP experts on GPU only if the whole model fits
        }
        printf("MTP: %s%s\n", has_mtp ? mp.c_str() : ("no manifest at " + mp + ", drafts off").c_str(),
               has_mtp && TensorCache::nextn.empty() ? " (MTP experts on CPU/DRAM, +1.71 GB VRAM for main experts)" : "");
    }

    // the MTP chain (QFN, dense models, M5N): its drafts' embeddings are the draft vocabulary's rows (M5N: token_embd's, in
    // mapped host memory). By default the 27B's (the 9B's steps are too short for its passes), M5N's (its layer is trained for
    // 3), and that of a package whose MTP layer is good for it (flashbang.mtp_depth) from 14000 MiB of VRAM on: with less the
    // embeddings cost too many resident experts
    const int depth = cfg.i("mtp_depth");   // (0: auto)
    size_t vram_mib = 0;
    for (int d = 0; d < ndev; d++) {
        const int lim = vram_limit.empty() ? 0 : d < (int)vram_limit.size() ? vram_limit[d] : vram_limit.back();
        vram_mib += std::min(gpu_info(gperm[d]).total >> 20, lim > 0 ? (size_t)lim : SIZE_MAX);
    }
    const bool deep = tc.model.hp.count("flashbang.mtp_depth") && vram_mib >= 14000;
    const int auto_depth = deep ? (int)tc.model.hpi("flashbang.mtp_depth") : dense && dn::NL >= 64 ? 3 : 1;
    qfn::mtp_depth = has_mtp && (!dvoc.empty() || A::m5n) ? std::clamp(depth > 0 ? depth : auto_depth, 1, 4)
                     : has_df                              ? depth > 0 ? std::min(depth, dfl::BS - 1) : dfl::BS - 1
                                                           : 1;
    qfn::dflash = has_df;
    qfn::mtp_min_p = (float)atof(cfg.s("mtp_min_p").c_str());
    if (qfn::mtp_min_p <= 0)
        qfn::mtp_min_p = has_df ? 0.2f : 0.5f;
    auto set_chain = [&] {
        qfn::mtp_chain = cfg.i("mtp_chain_streams") > 0 ? cfg.i("mtp_chain_streams") : dense ? has_df ? 16 : 8 : qfn::mtp_depth <= 1 ? 1 : has_df || A::m5n ? 2 : depth > 1 ? 4 : 1;
    };
    set_chain();
    qfn::sample_cands = cfg.b("sample_candidates");
    if (!dense) {
        qfn::mtp_q8 = cfg.b("mtp_q8");
        qfn::mtp_head_q4 = cfg.b("mtp_head_q4") && !dvoc.empty();
    }
    if (has_df)
        printf("DFlash2 drafts: up to %d a step, each while the chance that it and every one before it stand is %.2f or more\n",
               qfn::mtp_depth, qfn::mtp_min_p);
    else if (qfn::mtp_depth > 1)
        printf("MTP chain: up to %d drafts a step, each after the first at a draft-head probability of %.2f or more\n",
               qfn::mtp_depth, qfn::mtp_min_p);
    // copied drafts (QFN and M5N, while drafting): from the sequence's own context (rt/copy.h)
    qfn::copy_depth = (A::qfn || A::m5n) && !dense && (has_mtp || has_df) ? std::clamp(cfg.i("copy_drafts"), 0, qfn::CMAX) : 0;
    if (qfn::copy_depth)
        printf("copied drafts: up to %d a step, from the sequence's own context where they bring more tokens a second than the %s\n",
               qfn::copy_depth, has_df ? "DFlash2 drafter's" : "MTP layer's");
    const int nbuf = std::max(qfn::mtp_depth, qfn::copy_depth) + 1;   // a chain slot's recurrent-state buffers

    // The vision encoder in the archive (or beside a loose manifest); its projection must match the model's width.
    typename A::Vision venc;
    size_t vis_bytes = 0;   // its GPU VRAM weights and workspace (0: no vision or RAM-offloaded)
    bool vis_on = false, vis_cpu = false, vis_stream = false;
    if ((mode == "serve" || mode == "vision") && cfg.b("vision")) {
        const string vp = fbr::model_part(manifest, "vision");
        const int vgpu = cfg.i("vision_gpu");
        if constexpr (A::m5n) {
            size_t tot_vram = 0;
            for (int d = 0; d < ndev; d++)
                tot_vram += gpu_info(gperm[d]).total;
            // Offload M5N vision to pageable RAM with on-demand GPU streaming (0 MiB permanent VRAM, borrows idle wave
            // scratch between steps) when vision_gpu == -2 or auto on <56 GiB VRAM; vision_gpu == -3 forces CPU-only.
            if (vgpu == -3) {
                venc.cpu_mode = true;
                vis_cpu = true;
            } else if (vgpu == -2 || (vgpu < 0 && tot_vram < (56ull << 30))) {
                venc.cpu_mode = true;
                vis_stream = true;
            }
        }
        venc.dev = (int)(std::find(gperm.begin(), gperm.end(), vgpu) - gperm.begin());
        if (venc.dev >= ndev)
            venc.dev = most_sms(ndev);

        venc.max_tok = std::max(8, cfg.i("vision_max_tokens"));
        if (venc.load(vp, direct)) {
            vis_on = true;
            vis_bytes = (vis_cpu || vis_stream) ? 0 : venc.bytes();
        }
        if (vis_on && venc.nout != (dense ? dn::D : A::D)) {
            printf("vision: %s projects to %d, the model is %d wide\n", vp.c_str(), venc.nout, dense ? dn::D : A::D);
            vis_on = false;
            vis_cpu = false;
            vis_stream = false;
            vis_bytes = 0;
        }

        printf("vision: %s\n", vis_on ? (vis_stream ? (vp + ", up to " + to_string(venc.max_tok) + " tokens an image, RAM -> " +
                                                       gpu_name(venc.dev) + " streaming (0 MiB permanent VRAM, lazy-loaded)")
                                                    : vis_cpu ? (vp + ", up to " + to_string(venc.max_tok) + " tokens an image, RAM/CPU (0 MiB VRAM, lazy-loaded)")
                                                              : (vp + ", up to " + to_string(venc.max_tok) + " tokens an image, " + to_string(vis_bytes >> 20) +
                                                                 " MiB on " + gpu_name(venc.dev)))
                                            .c_str()
                                      : ("no manifest at " + vp + ", images off").c_str());
    }

    if (mode == "vision") {   // an image's embeddings, into <image>.f32 (to check the encoder against a reference)
        if (!vis_on)
            return 1;

        vis::Task t;
        std::ifstream f(image, std::ios::binary);
        f.read((char*)&t.w, 4).read((char*)&t.h, 4);
        t.rgb.resize((size_t)t.w * t.h * 3);
        f.read((char*)t.rgb.data(), t.rgb.size());
        Spaces sp;
        cudaStream_t st = nullptr;
        if (vis_stream) {
            if constexpr (A::m5n) {
                const size_t sb = venc.stream_bytes();
                Space* s = sp.add("vision stream scratch", venc.dev, sb);
                venc.set_scratch(s->alloc(sb - (1u << 20), "vision stream scratch"), sb - (1u << 20));
                CK(cudaSetDevice(venc.dev));
                CK(cudaStreamCreate(&st));
            }
        } else if (!vis_cpu) {
            venc.place(sp.add("vision", venc.dev, vis_bytes));
            CK(cudaStreamCreate(&st));
        }
        for (int r = 0; r < (vis_cpu ? 1 : vis_stream ? 2 : 3); r++) {
            const uint64_t t0 = now_ns();
            venc.encode(t, st);
            printf("%d x %d: %zu tokens in %.1f ms\n", t.w, t.h, t.emb.size() / venc.nout, (now_ns() - t0) / 1e6);
        }

        std::ofstream(image + ".f32", std::ios::binary).write((const char*)t.emb.data(), t.emb.size() * 4);
        if (st)
            CK(cudaStreamDestroy(st));
        return 0;
    }

    int n2 = 0;   // slots with a second state buffer: the ones that may draft (set once the slot count is known)
    // mtp_streams 0 (auto): 8; a dense model, Inkling 64; GLM 1 (its drafting slots' KDA states, 8 buffers of 81 MB each, would
    // take the VRAM of its experts); M5N 2 (from 4 streams its drafts' rows cost more than they bring)
    const int mtp_auto_n = dense || info->arch == Arch::INK ? 64 : A::glm ? 1 : A::m5n ? 2 : 8;
    auto mtp_streams = [&] { return cfg.i("mtp_streams") > 0 ? cfg.i("mtp_streams") : mtp_auto_n; };
    auto set_n2 = [&] { n2 = has_mtp || has_df ? A::qfn || A::glm || A::m5n ? std::min(slots, mtp_streams()) : slots : 0; };   // (DSF: no state buffers)

    // At least one full context, including when sizing the slots and expert cache.
    int auto_pages = 0;   // kv_pages 0: the sizing's choice (size_whole, size_part)
    auto context_pages = [&] { return (context_tokens + KP - 1) / KP; };
    auto kv_pages = [&] { return std::max(cfg.i("kv_pages") > 0 ? cfg.i("kv_pages") : auto_pages, context_pages()); };

    // ---- layer split and expert residency: the free VRAM of each GPU, less its reserve, dense weights and stage
    // buffers, holds experts. Default split: layers in proportion to each GPU's speed on a decode-sized GEMV over real
    // weights, one without experts counting as 0.6.
    typename A::XC xc;
    xc.full = cfg.b("expert_preload_all");
    xc.upload = cfg.s("expert_policy") == "upload" || cfg.s("expert_policy") == "hybrid";
    xc.hybrid = cfg.s("expert_policy") == "hybrid";
    if (!A::qfn && xc.upload) {
        printf("expert_policy %s: %s runs the cpu policy\n", cfg.s("expert_policy").c_str(), A::kind);
        xc.upload = xc.hybrid = false;
    }
    xc.spare_slots = !A::ink;
    xc.keep_host = xc.upload && cfg.b("expert_host_copies");
    xc.min_rows = std::max(1, cfg.i("expert_upload_rows"));
    xc.min_prefill = std::max(1, cfg.i("expert_upload_min"));
    xc.prefill_rows = std::max(0, cfg.i("expert_prefill_rows"));
    // DSpark's experts (DSF): a cache of their own, the hottest within mtp_expert_mib on the last GPU (-1: all), every
    // one preloaded in DRAM for the CPU to compute the rest; its residency stays as filled (no spares, no promotions)
    dsf::DCache dxc;
    dxc.full = dxc.upload = true;
    const bool spark = has_mtp && A::dsf;
    size_t spark_gpu = 0;   // its VRAM
    auto spark_bytes = [&] {
        size_t n = 0;
        for (auto& y : dxc.L)
            n += (size_t)dsf::SNE * y.bytes;
        return n;
    };
    auto spark_fill = [&] {
        for (auto& flag : dxc.on_gpu)
            flag = false;
        for (auto& y : dxc.L) {
            std::fill(y.slot.begin(), y.slot.end(), -1);
            y.ex.clear();
            y.slab = nullptr;
            y.dslot = nullptr;
            y.spares.clear();
            y.gpu = ndev - 1;
        }
        vector<size_t> c(ndev, 0);
        c[ndev - 1] = spark_gpu;
        if (spark)
            dxc.fill(vector<int>(dsf::SNB, ndev - 1), c, true);
    };
    vector<size_t> cap(ndev, 0);           // per GPU: its expert cache
    vector<size_t> freeb(ndev);            // per GPU: its free VRAM
    vector<size_t> dl(A::NL + 1, 0);     // QFN: dense bytes per layer, [NL]: the head
    function<vector<size_t>()> caps;       // QFN: each GPU's expert cache under the current settings
    function<vector<int>()> gpu_of;        // QFN: each layer's GPU
    auto per_gpu = [&](const vector<int>& v, int d, int none) { return d < (int)v.size() ? v[d] : v.empty() ? none : v.back(); };
    vector<int> bnd;   // layer ranges, GPU d: bnd[d] to bnd[d + 1] - 1

    // GPU d's VRAM outside the arenas: reserve_mib, else room for the graphs of its layers and of QFN's MTP chain (they grew by at
    // most 88% of this) and the 128 MiB below which none are captured (rt/graphs.h). Where a display is attached 1 GiB stays free
    // for other programs, beside what the driver and the kernels take (driver; the slack below has room for it): with less Windows
    // pages VRAM, and the whole GPU stops for 300 ms at a time. An image model beside the language model's layers fills GPUs that
    // had room to spare: a reserve_mib set without one is then too small, so it is at least this
    int driver = 1024;   // MiB (720 - 800 at the start, 150 - 300 more later)
    auto reserve = [&](int d) {
        const int64_t set = reserve_mib.empty() ? -1 : (int64_t)per_gpu(reserve_mib, d, 0) << 20;
        if (set >= 0 && (!image_model || extra))
            return set;
        const bool moe = A::qfn && !dense;
        const int chain =
            moe && has_mtp && qfn::mtp_depth > 1 && bnd[d + 1] == A::NL ? 40 + 12 * qfn::mtp_depth * (std::min(qfn::mtp_chain, 8) - 1) : 0;
        const int graphs = (int)(waves * (32 + (moe ? 0.5 : 0.36) * graph_max * (bnd[d + 1] - bnd[d]) + chain));
#ifdef _WIN32
        const int min_res = std::max(graphs + 512, 768);   // keep >= 600 MiB free for Windows WDDM + desktop/UI so VRAM never pages
#else
        const int min_res = std::max(graphs + 256, 512);
#endif
        return std::max(set, (int64_t)(gpu_info(gperm[d]).display ? graphs + 1024 + driver : min_res) << 20);
    };
    auto usable = [&](int d) {   // its free VRAM less the reserve, within its limit
        const int64_t f = (int64_t)freeb[d] - reserve(d), lim = (int64_t)per_gpu(vram_limit, d, 0) << 20;
        return lim > 0 ? std::min(f, lim) : f;
    };

    // a partly resident model's slots: their state (about 60 MB each over all layers with a bf16 GDN state, and 12 KV pages of 3
    // MB in f16) in
    // about 1/8 of the smallest GPU's free VRAM (or its limit), at most 32: 8 a wave at 4 waves, one GEMV pass (16 slots
    // made 4-token steps; 32 measured 22% more tokens/s under load, 48 less: two passes, fewer resident experts)
    auto auto_slots = [&] {
        const size_t per = A::slot_auto(sfmt, kvt, ndev);
        size_t f = SIZE_MAX;
        for (int d = 0; d < ndev; d++) {
            const int lim = per_gpu(vram_limit, d, 0);
            const size_t n = lim > 0 ? std::min(freeb[d], (size_t)lim << 20) : freeb[d];
            f = std::min(f, n - std::min(n, image_on(d)));
        }

        return (int)std::clamp<size_t>(f / 8 / per, 2, 32);
    };

    // the layer ranges from the split setting (each GPU's first layer after the first one's), else in proportion to the GPUs' speed, layer
    // l counting as cost[l] and the head as hl layers on the last
    vector<double> gemv_ms(ndev, 1.0);   // per GPU: the startup GEMV benchmark
    const vector<int> sp = cfg.list("split");
    const bool auto_split = (int)sp.size() != ndev - 1 || std::any_of(sp.begin(), sp.end(), [](int v) { return v <= 0; });
    auto set_bounds = [&](const vector<double>& cost, double hl) {
        const int nl = (int)cost.size();
        bnd.assign(1, 0);
        if (!auto_split) {
            bnd.insert(bnd.end(), sp.begin(), sp.end());
        } else {
            double tot = 0, acc = 0, all = 0, sum = 0;
            for (double t : gemv_ms)
                tot += 1 / t;
            for (double c : cost)
                all += c;
            for (int d = 0, l = 0; d + 1 < ndev; d++) {
                acc += 1 / gemv_ms[d] / tot;
                while (l < nl && sum + cost[l] / 2 <= (all + hl) * acc)   // the nearest boundary
                    sum += cost[l++];
                bnd.push_back(std::clamp(l, bnd.back() + 2, nl - 2 * (ndev - 1 - d)));
            }
        }

        bnd.push_back(nl);
    };

    auto stage_of = [&](int l) {   // the GPU of layer l
        int d = 0;
        while (d + 1 < ndev && l >= bnd[d + 1])
            d++;
        return d;
    };

    auto ranges = [&] {   // "0-27 on GPU0, 28-47 on GPU1"
        string r;
        for (int d = 0; d < ndev; d++)
            r += (d ? ", " : "") + to_string(bnd[d]) + "-" + to_string(bnd[d + 1] - 1) + " on " + gpu_name(d);
        return r;
    };

    auto gemv_str = [&] {   // "GPU0 27.9 us, GPU1 36.7 us"
        string r;
        char b[64];
        for (int d = 0; d < ndev; d++) {
            snprintf(b, sizeof b, "%sGPU%d %.1f us", d ? ", " : "", gpu_no(d), gemv_ms[d] * 1e3);
            r += b;
        }

        return r;
    };

    if (ndev > 1 && auto_split)
        bench_gemv(tc, ndev, gemv_ms, A::gemv_weight());

    // ---- the context, the slots and the KV pages, those left to auto (0). spare(d): GPU d's VRAM beside the whole model, its
    // workspaces and state, and slack (negative: that much short)
    function<int64_t(int)> spare;
    int64_t slack = 1ll << 30;
    const bool must_fit = dense || A::ink;   // no CPU experts
    auto layout = [&](int ctx, int ns, int np) {   // these where they are auto (np 0: one context's pages)
        if (auto_context)
            context_tokens = ctx;
        if (cfg.i("slots") > 0 || mode != "kbench")
            slots = cfg.i("slots") > 0 ? cfg.i("slots") : ns;
        auto_pages = np ? np : context_pages();
        set_n2();
        int64_t least = INT64_MAX;
        for (int d = 0; d < ndev; d++)
            least = std::min(least, spare(d));
        return least >= 0;
    };
    auto most = [](int lo, int hi, auto ok) {   // the most of lo .. hi that is ok (lo is)
        while (lo < hi) {
            const int m = (lo + hi + 1) / 2;
            if (ok(m))
                lo = m;
            else
                hi = m - 1;
        }
        return lo;
    };
    const int longest = (int)std::min<double>(KP * KPS, native * (double)yarn_factor);
    static constexpr int kContexts[] = { 262144, 196608, 131072, 98304, 65536, 49152, 32768 };

    // every weight on the GPUs: the longest context whose pages fit beside 4 slots, 8 from 98304 tokens and 16 from 196608; then
    // up to 64 slots of 4096 tokens each, and KV pages in the rest. tight: the longest that fits at all, with 2 slots. False:
    // the model does not fit
    auto size_whole = [&](bool tight) {
        bool ok = false;
        slack = tight ? 256ll << 20 : 1ll << 30;
        driver = tight ? 1024 : 0;
        if (tight) {
            for (int c = 32768; c >= 4096 && !ok; c /= 2)
                ok = layout(c, 2, 0);
            return ok;
        }

        for (int c : kContexts)
            if (c <= longest && (ok = layout(c, c >= 196608 ? 16 : c >= 98304 ? 8 : 4, 0)))
                break;
        if (!ok)
            return false;

        const int c = context_tokens, p0 = auto_pages, s0 = slots;
        auto pages = [&](int n) { return n > s0 ? std::max(p0, 32 * n) : p0; };
        const int ns = most(s0, std::max(s0, 64), [&](int n) { return layout(c, n, pages(n)); }), np = pages(ns);
        layout(c, ns, most(np, std::clamp(ns * context_pages(), np, std::max(np, 8192)), [&](int n) { return layout(c, ns, n); }));
        return true;
    };

    // some experts on the CPU: every page costs residency, so a context's pages (32768 tokens at least) and up to 32 a slot in
    // a tenth of the VRAM, 12 a slot at least; a GPU without room for that: shorter contexts, fewer slots
    function<int64_t(int)> room;   // GPU d's VRAM for experts
    auto size_part = [&] {
        driver = 1024;
        int64_t all = 0;
        for (int d = 0; d < ndev; d++)
            all += usable(d);
        const int tenth = (int)(all / 10 / (int64_t)(A::token_bytes(kvt) * KP + A::page_extra()));
        int c = 32768, ns = cfg.i("slots") > 0 ? cfg.i("slots") : auto_slots();   // (pages for the slots there will be)
        for (int x : kContexts)
            if (x <= longest && x / KP <= tenth) {
                c = x;
                break;
            }
        for (;; c /= 2, ns = std::max(std::min(ns, 2), ns / 2)) {
            layout(c, ns, std::max(std::min(tenth, 32 * ns), 12 * ns));
            bool ok = true;
            for (int d = 0; d < ndev; d++)
                ok &= room(d) >= 256ll << 20;
            if (ok || c <= 4096)
                return;
        }
    };

    // a layer split by speed that leaves a GPU short: stage boundaries moved, from one of cuts to the next, while less is
    // missing; as it was if that does not make the model fit
    auto balance = [&](const vector<int>& cuts) {
        auto missing = [&] {
            int64_t n = 0;
            for (int d = 0; d < ndev; d++)
                n += std::max<int64_t>(0, -spare(d));
            return n;
        };
        const vector<int> speed = bnd;
        int64_t m = missing();
        for (bool moved = true; m && moved;) {
            moved = false;
            const vector<int> was = bnd;
            vector<int> best = bnd;
            for (int d = 1; d < ndev; d++)
                for (int step : { -1, 1 }) {
                    const int i = (int)(std::find(cuts.begin(), cuts.end(), was[d]) - cuts.begin()) + step;
                    if (i < 0 || i >= (int)cuts.size() || cuts[i] <= was[d - 1] || cuts[i] >= was[d + 1])
                        continue;

                    bnd = was;
                    bnd[d] = cuts[i];
                    if (const int64_t n = missing(); n < m)
                        m = n, best = bnd, moved = true;
                }
            bnd = best;
        }

        if (m)
            bnd = speed;
    };

    // the sizes: the whole model where it fits (at the start, start: with one wave a GPU, and an automatic split moved to make it
    // fit)
    auto size_state = [&](bool start, const vector<int>& cuts) {
        const int w = waves;
        if (start && cfg.i("waves") <= 0 && waves == 2 * ndev && ndev > 1)
            waves = ndev;   // (no CPU legs to hide, bigger batches)
        bool whole = size_whole(false);
        if (!whole && start && auto_split && ndev > 1) {
            layout(32768, 4, 0);
            balance(cuts);
            whole = size_whole(false);
        }

        if (!whole && must_fit && !size_whole(true) && start && auto_split && ndev > 1) {
            layout(4096, 2, 0);
            balance(cuts);
            size_whole(true);
        }

        if (!whole && !must_fit) {
            waves = w;
            size_part();
        }

        auto_context = false;   // (the rest of the engine is built for it)
    };

    if (dense) {
        for (int d = 0; d < ndev; d++) {
            size_t tot;
            CK(cudaSetDevice(d));
            CK(cudaFree(0));
            CK(cudaMemGetInfo(&freeb[d], &tot));
        }

        auto layer_of = [](const string& n) { return n.rfind("blk.", 0) == 0 ? atoi(n.c_str() + 4) : -1; };

        // the head counts as its bytes in layers; with drafts at every load the MTP layer and the draft head too
        double hl = 0;
        if (ndev > 1 && auto_split) {
            size_t lb = 0;
            for (auto& [name, t] : tc.model.t)
                if (TensorCache::dense(name) && layer_of(name) >= 0 && layer_of(name) < dn::NL)
                    lb += t.size;
            const double hb = (double)tc.model.get("output.weight").size;
            double xb = hb;
            if (has_mtp && mtp_streams() >= 64) {   // drafting at every load: the last GPU also runs the MTP layer
                for (auto& [name, t] : tc.model.t)
                    if (layer_of(name) == dn::NL)
                        xb += t.size;
                xb += hb * (dvoc.empty() ? dn::NV : (int)dvoc.size()) / dn::NV;
            }

            hl = xb * dn::NL / lb;
            printf("decode GEMV (attn_qkv of 12 layers, 4 rows): %s; the head as %.1f layers\n", gemv_str().c_str(), hl);
        }

        set_bounds(vector<double>(dn::NL, 1), hl);

        spare = [&](int d) {
            dn::Model m(tc, nullptr, nullptr, bnd[d], bnd[d + 1], slots);
            m.npage = kv_pages();
            m.kvt = kvt;
            m.sfmt = sfmt;
            m.n2 = n2;
            m.has_mtp = has_mtp && d == ndev - 1;
            m.dvoc = dvoc;
            int64_t used = waves * m.vram_bytes() + m.state_bytes() + (d == venc.dev ? vis_bytes : 0) + image_on(d);
            for (auto& [name, t] : tc.model.t) {
                const int l = layer_of(name);
                if (TensorCache::dense(name) && (l >= 0 ? stage_of(l) : ndev - 1) == d)
                    used += t.size;
            }

            return usable(d) - used - slack;
        };

        vector<int> cuts;
        for (int l = 1; l < dn::NL; l++)
            cuts.push_back(l);
        size_state(true, cuts);
        int64_t missing = 0;
        slack = 0;
        for (int d = 0; d < ndev; d++)
            missing += std::max<int64_t>(0, -spare(d) - reserve(d));
        if (missing) {   // (the front end shows this line)
            fprintf(stderr, "%s does not fit on %d GPU%s: %.1f GiB short. To free VRAM: a smaller context (the KV cache takes %.1f GiB), fewer "
                    "slots%s%s, more GPUs or a smaller quant\n", info->name, ndev, ndev == 1 ? "" : "s", missing / 1073741824.0,
                    (double)dn::NATT * 2 * dn::AKV * dn::AD * kv_bytes(kvt) * KP * kv_pages() / 1073741824.0, vis_bytes ? ", vision off" : "",
                    image_model && !extra ? ", the image model unloaded" : "");
            return 1;
        }

        printf("layers %s; %d slots\n", ranges().c_str(), slots);
    }

    if (!dense) {
        xc.init(tc.model);
        if (xc.full) {   // every expert in DRAM only when they fit beside the reserve
            size_t avail, total, all = 0;
            host_memory(avail, total);
            for (auto& y : xc.L)
                all += (size_t)A::NE * y.bytes;
            if (all + image_ram + ram_reserve(total) > avail) {
                xc.full = false;
                printf("expert_preload_all: %.1f GiB of experts do not fit in %.1f GiB of available RAM beside a %.0f GiB reserve; "
                       "a DRAM cache instead\n",
                       all / 1073741824.0, avail / 1073741824.0, ram_reserve(total) / 1073741824.0);
            }
        }
        if (tc.model.find("per_layer_token_embd.weight")) {   // the n-gram rows: the whole table when the cache holds it and
            // it is preloaded, else an LRU of rows
            const fbr::Tensor& tab = tc.model.get("per_layer_token_embd.weight");
            const size_t ncap = (size_t)ngram_mib() << 20;
            if (cfg.s("preload") != "off" && ncap >= tab.size)
                tc.ngram.init_flat(tab.nb1(), tab.size);
            else
                tc.ngram.init(tab.nb1(), ncap);
        }

        if (stats.empty())
            stats = manifest.substr(0, manifest.find_last_of("/\\") + 1) +
                    (string(info->id) == "qfn" ? "expert-stats.bin" : "expert-stats-" + string(info->id) + ".bin");
        xc.load(stats);
        if (spark) {
            dxc.init(tc.model, "mtp.");
            dxc.load(stats.substr(0, stats.size() - 4) + "-dspark.bin");
            spark_gpu = cfg.i("mtp_expert_mib") < 0 ? spark_bytes() : std::min(spark_bytes(), (size_t)std::max(0, cfg.i("mtp_expert_mib")) << 20);
        }
        for (int d = 0; d < ndev; d++) {
            size_t tot;
            CK(cudaSetDevice(d));
            CK(cudaFree(0));
            CK(cudaMemGetInfo(&freeb[d], &tot));
        }

        for (auto& [name, t] : tc.model.t)
            if (TensorCache::dense(name))
                dl[name.rfind("blk.", 0) == 0 ? atoi(name.c_str() + 4) : A::NL] += (t.size + 255) / 256 * 256 + 64;

        // the VRAM for experts per GPU: what is free less the reserve, the dense weights, workspaces and state; within the GPU's
        // VRAM limit, and for the cache within its expert cap
        room = [&](int d) {
            const int a = bnd[d], b = bnd[d + 1];
            typename A::Model qm(tc, nullptr, nullptr, &xc, a, b, slots);
            qm.npage = kv_pages();
            qm.kvt = kvt;
            qm.sfmt = sfmt;
            qm.n2 = n2;
            qm.has_mtp = has_mtp && b == A::NL;
            qm.dvoc = dvoc;
            size_t used = waves * qm.vram_bytes() + qm.state_bytes() + (d == ndev - 1 ? dl[A::NL] + spark_gpu + dsf::SNB * 4096 : 0) +
                          (size_t)A::NL * 4096 + (d == venc.dev ? vis_bytes : 0) + image_on(d);
            for (int l = a; l < b; l++)
                used += dl[l];
            return usable(d) - (int64_t)used;
        };
        caps = [&] {
            vector<size_t> c(ndev);
            for (int d = 0; d < ndev; d++) {
                const int lim = per_gpu(expert_mib, d, 0);
                c[d] = (size_t)std::max<int64_t>(0, room(d));
                if (lim > 0)
                    c[d] = std::min(c[d], (size_t)lim << 20);
            }

            return c;
        };
        spare = [&](int d) {
            const int64_t lim = (int64_t)per_gpu(expert_mib, d, 0) << 20, r = room(d);
            int64_t n = (int64_t)A::NL * 4096;
            for (int l = bnd[d]; l < bnd[d + 1]; l++)
                n += (int64_t)A::NE * xc.L[l].bytes;
            return (lim > 0 ? std::min(r, lim) : r) - n - slack;
        };

        gpu_of = [&] {
            vector<int> g(A::NL);
            for (int l = 0; l < A::NL; l++)
                g[l] = stage_of(l);
            return g;
        };

        // layers in proportion to speed: the stages take turns per wave, the slowest one sets the pace. The head counts as
        // its bytes in layers: a layer's dense weights and the experts a heavy-load wave (16 rows) touches
        double hl = 0;
        if (ndev > 1 && auto_split) {
            double lb = 0;
            for (int l = 0; l < A::NL; l++)
                lb += dl[l] + A::NE * (1 - std::pow(1 - (double)A::TOPK / A::NE, 16)) * xc.L[l].bytes;
            hl = (double)tc.model.get("output.weight").size * A::NL / lb;
            printf("decode GEMV (attn_qkv of 12 layers, 4 rows): %s; the head as %.1f layers\n", gemv_str().c_str(), hl);
        }

        vector<double> cost(A::NL, 1);
        for (int l = 0; l < A::NL; l++)
            if (!xc.L[l].bytes)
                cost[l] = 0.6;   // (GLM's dense layers: their GPU time beside the others', 16 streams a wave)
        set_bounds(cost, hl);
        vector<int> cuts;   // the stage boundaries allowed: DSF's where no later layer reads an earlier stage's latents or picks
        {
            typename A::Model probe(tc, nullptr, nullptr, &xc, 0, A::NL, 1);
            for (int c = 1; c < A::NL; c++)
                if (A::cut_ok(probe, c))
                    cuts.push_back(c);
        }
        if constexpr (!A::qfn) {
            for (size_t d = 1; d + 1 < bnd.size(); d++) {   // the nearest that leaves one for each later boundary
                const size_t later = bnd.size() - 2 - d;
                int best = -1;
                for (size_t i = 0; i + later < cuts.size(); i++)
                    if (cuts[i] > bnd[d - 1] && (best < 0 || std::abs(cuts[i] - bnd[d]) < std::abs(best - bnd[d])))
                        best = cuts[i];
                if (best != bnd[d])
                    printf("split: GPU%zu from layer %d, not %d (a stage starts where its layers read no earlier picks)\n", d, best, bnd[d]);
                bnd[d] = best;
            }
        }

        size_state(true, cuts);

        // the residency: the hottest experts that fit (INK: every expert, or nothing runs)
        cap = caps();
        xc.fill(gpu_of(), cap, true);
        if (A::ink && xc.resident() < A::NL * A::NE) {   // what is missing, and what would free it (the front end shows this line)
            size_t short_b = 0;
            for (int d = 0; d < ndev; d++) {
                size_t x = 0;
                for (int l = bnd[d]; l < bnd[d + 1]; l++)
                    x += (size_t)A::NE * xc.L[l].bytes;
                short_b += x > cap[d] ? x - cap[d] : 0;
            }

            const double gib = 1073741824.0, kv_b = (double)(A::token_bytes(kvt) * KP + A::page_extra()) * kv_pages();
            char more[160] = "";
            if (vis_bytes)
                snprintf(more, sizeof more, ", vision off (%.1f GiB)", vis_bytes / gib);
            if (slots > 2)
                strcat(more, ", fewer slots");
            if (image_model && !extra)
                strcat(more, ", the image model unloaded");
            fprintf(stderr, "%s does not fit on %d GPU%s: %d of its %d experts fit, %.1f GiB short (every expert must be on the GPUs). "
                    "To free VRAM: a smaller context (its KV cache takes %.1f GiB)%s, more GPUs or a smaller quant\n",
                    info->name, ndev, ndev == 1 ? "" : "s", xc.resident(), A::NL * A::NE, short_b / gib, kv_b / gib, more);
            return 1;
        }
        spark_fill();
        for (int l = 0; l < A::NL; l++)
            xc.L[l].gpu = stage_of(l);
        if (spark)
            printf("DSpark: %d of %d experts on GPU%d (%.2f GiB, mtp_expert_mib %d), the rest on the CPU from DRAM (%.2f GiB)\n",
                   dxc.resident(), dsf::SNB * dsf::SNE, gpu_no(ndev - 1), dxc.bytes_on(ndev - 1) / 1073741824.0, cfg.i("mtp_expert_mib"),
                   spark_bytes() / 1073741824.0);
        const uint64_t tot = xc.total();
        uint64_t hit = 0;
        for (int l = 0; l < A::NL; l++)
            for (int e : xc.L[l].ex)
                if (e >= 0)
                    hit += xc.cnt[l * A::NE + e];
        printf("layers %s; %d waves, %d slots, %d of %d experts resident, %.1f%% of %llu counted routings (%s)\n", ranges().c_str(), waves,
               slots, xc.resident(), A::NL * A::NE, tot ? 100.0 * hit / tot : 0.0, (unsigned long long)tot, stats.c_str());
    }

    printf("context: %d tokens%s, %d KV pages (%.1f contexts), YaRN factor %.3g (native %d)\n", context_tokens,
           cfg.i("context") > 0 ? "" : " (auto)", kv_pages(), (double)kv_pages() / context_pages(), yarn_factor, native);
    if (context_tokens > native * (double)yarn_factor)
        printf("context: past the %d tokens the model knows: yarn_factor extends them\n", (int)(native * yarn_factor));
    tc.assign(bnd);

    // ---- memory spaces
    Spaces spaces;
    vector<GraphMemory> graph_memory(ndev);
    vector<Space*> vram, xs, ss;      // per GPU: weights and workspaces, experts, sequence state
    auto state_bytes = [&](int d) {   // GPU d's sequence state
        if (dense) {
            dn::Model dm(tc, nullptr, nullptr, bnd[d], bnd[d + 1], slots);
            dm.npage = kv_pages();
            dm.kvt = kvt;
            dm.sfmt = sfmt;
            dm.n2 = n2;
            dm.has_mtp = has_mtp && d == ndev - 1;
            dm.dvoc = dvoc;
            return dm.state_bytes();
        }

        typename A::Model qm(tc, nullptr, nullptr, &xc, bnd[d], bnd[d + 1], slots);
        qm.npage = kv_pages();
        qm.kvt = kvt;
        qm.sfmt = sfmt;
        qm.n2 = n2;
        qm.has_mtp = has_mtp && d == ndev - 1;
        qm.dvoc = dvoc;
        return qm.state_bytes();
    };

    for (int d = 0; d < ndev; d++) {
        const int a = bnd[d], b = bnd[d + 1];
        typename A::Model qm(tc, nullptr, nullptr, &xc, a, b, slots);   // their workspaces' sizes
        qm.has_mtp = has_mtp && b == A::NL;
        qm.dvoc = dvoc;
        dn::Model dm(tc, nullptr, nullptr, a, b, slots);
        dm.has_mtp = has_mtp && d == ndev - 1;
        const size_t weights = tc.dense_bytes[d] + tc.ents.size() * 64;
        const size_t work = waves * (dense ? dm.vram_bytes() : qm.vram_bytes());
        vram.push_back(spaces.add(gpu_name(d) + " VRAM", d, weights + work));
        ss.push_back(spaces.add(gpu_name(d) + " state", d, state_bytes(d)));
        if (!dense)
            xs.push_back(spaces.add(gpu_name(d) + " experts", d, xc.bytes_on(d) + (size_t)A::NL * 4096 + (spark ? dxc.bytes_on(d) + dsf::SNB * 4096 : 0)));
        graph_memory[d].space = spaces.add(gpu_name(d) + " graphs/driver", d, 0);
    }

    if (vis_bytes)
        venc.place(spaces.add(gpu_name(venc.dev) + " vision", venc.dev, vis_bytes));
    Space *image_space = nullptr, *image_host = nullptr;
    if (image_model) {
        image_space = spaces.add(gpu_name(image_model->dev) + " image", image_model->dev, image_bytes);
        image_host = spaces.add("image host", -1, image_ram);
        image_model->lora_host = spaces.add("image LoRAs", -1, 0);
    }
    CK(cudaSetDevice(0));
    const size_t stage_pinned = dense ? waves * ((ndev - 1) * dn::Model::pinned_bytes(false) + dn::Model::pinned_bytes(true))
                                      : waves * ((ndev - 1) * A::Model::pinned_bytes(false) + A::Model::pinned_bytes(true));
    Space* pinned = spaces.add("pinned host", -1, stage_pinned);
    // the load staging ring: K chunks a GPU, each at least an expert bundle (DSF's are larger than TensorCache::CH, DSpark's
    // larger still)
    size_t ring_ch = TensorCache::CH;
    for (auto& y : xc.L)
        ring_ch = std::max(ring_ch, (y.bytes + 4095) / 4096 * 4096);
    for (auto& y : dxc.L)
        ring_ch = std::max(ring_ch, spark ? (y.bytes + 4095) / 4096 * 4096 : 0);
    Space* loading = spaces.add("model load staging", -1, ndev * TensorCache::K * ring_ch);
    tc.place(vram);
    if (!dense) {
        xc.place(xs);
        if (spark)
            dxc.place(xs);
        size_t mb = 0;
        for (auto& y : xc.L)
            mb = std::max(mb, (y.bytes + 4095) / 4096 * 4096);
        const size_t pb = (size_t)A::XC::PB * 32;   // per GPU: 2 * PB pairs of int64
        const size_t back = xc.full ? 0 : A::XC::BACK * mb;
        Space* ps = spaces.add("expert promotion staging", -1, A::XC::RING * mb + back + ndev * (pb + 4096));
        xc.ring = ps->alloc(A::XC::RING * mb, "promotion staging", 4096);
        if (back)
            xc.back = ps->alloc(back, "demotion staging", 4096);
        for (int d = 0; d < ndev; d++)
            xc.patch.push_back((int64_t*)ps->alloc(pb, "promotion slot-map patches", 4096));
    }

    vector<uint8_t*> ring;   // per GPU: the load staging ring
    for (int d = 0; d < ndev; d++)
        ring.push_back(loading->alloc(TensorCache::K * ring_ch, "load staging ring", 4096));

    // ---- telemetry and the lanes
    Net net;
    Pump pump(net);
    pump.crow = g_tel.add_row("conductor", "host");
    for (int w = 0; w < waves; w++) {
        const int r = g_tel.add_row("wave " + to_string(w), "steps");
        if (!w)
            pump.wrow = r;
    }

    vector<unique_ptr<GpuLane>> gl;
    for (int d = 0; d < ndev + extra; d++)
        gl.push_back(make_unique<GpuLane>(d, d, [](GpuLane&) { cu_init(); }));
    if (!dense) {   // between the GPUs' rows and the CPU workers'
        g_tel.xrow = g_tel.add_row("experts misses", "experts");
        g_tel.add_row("experts promotions", "experts");
    }
    const int kv_row = g_tel.add_row("KV copies", "KV");   // the KV store's (rt/kvstore.h): its copies, then its files
    g_tel.add_row("KV files", "KV");
    vector<GpuLane*> gpu;
    img::Dreaming::Look look;   // the dream_ settings
    bool dream_longest = false, dream_end = true;   // dream_follow, dream_follow_end
    uint32_t dream_pin = 0;    // the reply chosen on the Dashboard
    uint32_t dreamt = 0;       // the reply of the last frame, while it has no last one
    auto lanes = [&] {   // the GPU lanes' live settings
        look = { cfg.b("dream"), cfg.choice("dream_mode") == 1, atoi(cfg.s("dream_size").c_str()), cfg.i("dream_steps"), cfg.i("dream_noise") / 100.f,
                 cfg.choice("dream_seed") == 1, (float)atof(cfg.s("dream_gain").c_str()), cfg.i("dream_tokens"),
                 (float)atof(cfg.s("dream_no_text").c_str()) };
        dream_longest = cfg.choice("dream_follow") == 1;
        dream_end = cfg.b("dream_follow_end");
        xc.tail = cfg.b("tail_skip");
        for (auto& g : gl) {
            g->poll_max_us = cfg.i("poll_max_us");
            g->poll_spin_us = cfg.i("poll_spin_us");
            g->drafts_first = cfg.i("drafts_first") ? cfg.i("drafts_first") > 0 : A::glm;
            g->image_share = std::clamp(cfg.i("image_share"), 1, 100);
        }
    };

    for (int d = 0; d < ndev; d++)
        gpu.push_back(gl[d].get());
    lanes();

    // one pool of CPU workers: queue 0 shared (routing, sampling, dense-model glue), queue 1 + d CPU domain d's experts.
    // A worker serves its domain's queue and the shared one, and helps the other domains when both are empty
    CpuPool cpool;
    for (size_t d = 0; d < dcpus.size(); d++) {
        for (int k = 0; k < dworkers[d]; k++) {
            cpool.serve.push_back({ 1 + (int)d, 0 });
            cpool.steal.emplace_back();
            for (size_t o = 0; o < dcpus.size(); o++)
                if (o != d)
                    cpool.steal.back().push_back(1 + (int)o);
            if (!wcpus.empty())
                cpool.pin.push_back(dcpus[d][k % dcpus[d].size()]);
            cpool.wname.push_back("CPU w" + to_string(cpool.wname.size()) + (dcpus.size() > 1 ? " d" + to_string(d) : ""));
        }
    }

    cpool.start(1 + (int)dcpus.size(), "CPU");
    CpuLane cpu(ndev + extra, "CPU", &cpool, 0, workers);
    vector<unique_ptr<CpuLane>> dlanes;   // per CPU domain: its queue
    for (size_t d = 0; d < dcpus.size(); d++)
        dlanes.push_back(make_unique<CpuLane>(ndev + extra + 2 + (int)d, "CPU d" + to_string(d), &cpool, 1 + (int)d, dworkers[d]));
    // the expert DRAM cache: expert_dram_mib, or (-1) every CPU expert as far as the RAM available at the start allows
    // beside the n-gram (a model with a table) and snapshot caches (which fill as they go) and the reserve; an auto
    // snapshot cache makes way for it, down to 1 GiB (a snapshot it drops is still on disk; an expert is read every miss)
    const bool ngram_tab = tc.model.find("per_layer_token_embd.weight");
    auto cpu_room = [&](size_t& cpu) {   // the non-resident experts' bundles; returns the RAM for them and the snapshots
        cpu = 0;
        for (int l = 0; l < A::NL; l++)
            cpu += (size_t)(A::NE - xc.resident_of(l)) * xc.L[l].bytes;
        const size_t other = ram_reserve(ram_total) + ((size_t)(ngram_tab ? ngram_mib() : 0) << 20) + (spark ? spark_bytes() : 0);
        return ram_avail > other ? ram_avail - other : 0;
    };
    auto kv_dram = [&]() -> size_t {
        const size_t mib = (size_t)snapshot_mib() << 20;
        if (dense || xc.full || cfg.i("kv_dram_mib") >= 0 || cfg.i("expert_dram_mib") >= 0)
            return mib;
        size_t cpu;
        const size_t room = cpu_room(cpu);
        return std::clamp<size_t>(room > cpu ? room - cpu : 0, 1ull << 30, mib);
    };
    auto expert_dram = [&]() -> size_t {
        if (cfg.i("expert_dram_mib") >= 0)
            return (size_t)cfg.i("expert_dram_mib") << 20;
        size_t cpu;
        const size_t room = cpu_room(cpu), kv = kv_dram();
        return std::max<size_t>(std::min(cpu, room > kv ? room - kv : 0), 2ull << 30);
    };

    if (!dense) {
        vector<CpuLane*> v;
        for (auto& l : dlanes)
            v.push_back(l.get());
        xc.domains(v, expert_dram());
        dxc.domains(v, 0);
        if (cfg.i("expert_dram_mib") < 0 && !xc.full)
            printf("expert DRAM cache (auto): %.1f GiB of %.1f GiB available RAM (%.0f GiB in all, %.0f GiB kept free, snapshots "
                   "%.1f GiB)\n",
                   expert_dram() / 1073741824.0, ram_avail / 1073741824.0, ram_total / 1073741824.0, ram_reserve(ram_total) / 1073741824.0,
                   kv_dram() / 1073741824.0);
    }

    CpuLane io(ndev + extra + 1, "IO", cfg.i("io_workers") > 0 ? cfg.i("io_workers") : workers);
    xc.io = &io;
    dxc.io = &io;
    pump.pool = &cpool;
    name_thread("conductor");
    pump.xc = &xc;
    pump.waves = waves;
    pump.workers = workers;
    pump.slots = slots;
    if (!trace_path.empty())
        pump.trace_open(trace_path);
    unique_ptr<img::Imager> imager;
    if (image_model)
        imager.reset(new img::Imager{ *image_model, gl[image_model->dev].get(), &io, net });
    if (imager)
        imager->loras(image_loras);

    // ---- the front end link: requests, cancels and settings in; hello, telemetry, settings and tokens out
    mutex rq_mu;                                // guards the next seven, written by the link's reader thread
    deque<Request> rq;                          // requests waiting for a slot
    vector<shared_ptr<img::Task>> image_rq;     // requests for images
    vector<string> lora_rq;                     // and the image model's LoRAs
    vector<pair<uint64_t, uint32_t>> cancels;   // client and cancelled request id
    vector<string> sets;                        // F_SET bodies from the front end
    atomic<bool> heap_req{ false };
    inspect::Worker inspector(tc.model);
    const string tensor_info = inspect::catalog(tc.model);
    string cfg_json = cfg.json();
    net.on_msg = [&](uint16_t ty, string p) {
        heap::Scope scope(heap::Requests);
        if (ty == F_HEAP) {
            heap_req = true;
            g_inbox.wake();
            return;
        }

        if (ty == F_TENSOR && !p.empty() && p.size() < 256) {
            inspector.request(std::move(p));
            return;
        }

        const uint32_t* u = (const uint32_t*)p.data();
        lock_guard l(rq_mu);
        if (ty == F_SUBMIT && p.size() >= 32) {
            Request r;
            r.client = net.client;
            r.id = u[0];
            r.max_new = u[1];
            memcpy(&r.temp, &u[2], 4);
            r.top_k = u[3];
            memcpy(&r.top_p, &u[4], 4);
            r.seed = u[5];
            const uint32_t ns = u[6], nt = u[7];
            if (p.size() < (8 + ns + nt) * 4)
                return;

            r.stop.assign(u + 8, u + 8 + ns);
            r.tok.assign(u + 8 + ns, u + 8 + ns + nt);
            size_t o = (8 + ns + nt) * 4;   // then its images: a count, per image p0 nx ny w h and the bytes (to 4)
            const uint32_t ni = p.size() >= o + 4 ? *(const uint32_t*)(p.data() + o) : 0;
            o += 4;
            for (uint32_t i = 0; i < ni && p.size() >= o + 20; i++) {
                const uint32_t* h = (const uint32_t*)(p.data() + o);
                Request::Image im{ (int)h[0], (int)h[1], (int)h[2], (int)h[3], (int)h[4], {} };
                const size_t nb = (size_t)im.w * im.h * 3;
                o += 20;
                if (p.size() < o + nb)
                    break;

                im.rgb.assign(p.data() + o, p.data() + o + nb);
                im.hash = 1469598103934665603ull ^ ((uint64_t)im.w << 32 | (uint32_t)im.h);   // FNV-1a over 8-byte words
                for (size_t i = 0; i < nb; i += 8) {
                    uint64_t v = 0;
                    memcpy(&v, im.rgb.data() + i, std::min<size_t>(8, nb - i));
                    im.hash = (im.hash ^ v) * 1099511628211ull;
                }
                o += (nb + 3) / 4 * 4;
                r.imgs.push_back(std::move(im));
            }

            const uint32_t nk = p.size() >= o + 4 ? *(const uint32_t*)(p.data() + o) : 0;   // then its cache points
            for (uint32_t i = 0; i < nk && p.size() >= o + 8 + i * 4; i++)
                r.keep.push_back(*(const int*)(p.data() + o + 4 + i * 4));
            std::sort(r.keep.begin(), r.keep.end());
            o += 4 + (size_t)nk * 4;
            r.sampling = { r.temp, r.top_p, (int)r.top_k };
            if (p.size() >= o + 4)
                r.min_new = *(const int*)(p.data() + o);   // then its minimum of new tokens
            o += 4;
            if (p.size() >= o + 24) {
                memcpy(&r.sampling.min_p, p.data() + o, 16);
                memcpy(&r.sampling.repeat_last_n, p.data() + o + 16, 4);
                const uint32_t nb = *(const uint32_t*)(p.data() + o + 20);
                o += 24;
                for (uint32_t i = 0; i < nb && p.size() >= o + 8; i++, o += 8) {
                    int t;
                    float b;
                    memcpy(&t, p.data() + o, 4);
                    memcpy(&b, p.data() + o + 4, 4);
                    if (t >= 0 && t < A::NV && std::isfinite(b))
                        r.bias.push_back({ t, b });
                }
            }

            if (p.size() >= o + 16) {   // then a reasoning budget: its tokens, the token that ends reasoning, the close, the
                const uint32_t* h = (const uint32_t*)(p.data() + o);   // tokens that end inside a character
                if (p.size() >= o + 16 + ((size_t)h[2] + h[3]) * 4 && h[1] < (uint32_t)A::NV) {
                    r.think = (int)h[0];
                    r.think_end = (int)h[1];
                    r.close.assign(h + 4, h + 4 + h[2]);
                    r.partial.assign(h + 4 + h[2], h + 4 + h[2] + h[3]);
                }
            }

            rq.push_back(std::move(r));
        } else if (ty == F_IMAGE && imager) {
            if (auto t = img::request(p, net.client))
                image_rq.push_back(std::move(t));
        } else if (ty == F_LORAS && imager) {
            lora_rq.push_back(std::move(p));
        } else if (ty == F_CANCEL && p.size() >= 4) {
            cancels.push_back({ net.client, u[0] });
        } else if (ty == F_SET) {
            sets.push_back(p);
        }

        g_inbox.wake();
    };

    net.on_disconnect = [] { g_inbox.wake(); };
    string memory_info = ",\"memory\":{\"kind\":\"" + string(dense ? "dense" : A::kind) + "\",\"devices\":[";
    for (int d = 0; d < ndev + extra; d++)
        memory_info += (d ? "," : "") + device_json(d, d < ndev ? freeb[d] : image_free);

    size_t expert_bytes = 0;
    if (!dense)
        for (int l = 0; l < A::NL; l++)
            expert_bytes += xc.L[l].bytes * A::NE;
    const auto* ng_table = tc.model.find("per_layer_token_embd.weight");
    memory_info += "],\"expert_bytes\":" + to_string(expert_bytes) + ",\"ngram_bytes\":" + to_string(ng_table ? ng_table->size : 0) +
                   ",\"layer_experts\":" + to_string(dense ? 0 : A::NE) + "}";
    fio::BlobLru* snapshot_cache = nullptr;
    pump.graph_stats = [&] {
        string r = "[";
        for (int d = 0; d < ndev; d++)
            r += (d ? "," : "") + string("{\"blocked\":") + (graph_memory[d].blocked ? "true" : "false") +
                 ",\"direct\":" + to_string(graph_memory[d].bypassed) + "}";
        return r + "]";
    };
    WddmBudget wddm;
    wddm.init(ndev + extra);
    pump.wddm_stats = [&] { return wddm.json(); };
    pump.cache_stats = [&] {
        size_t ng_used, ng_cap, kv_used = 0, kv_cap = 0, ex_cap = 0;
        {
            lock_guard l(tc.ngram.mu);
            ng_used = tc.ngram.flat_n ? tc.ngram.flat_n : tc.ngram.data.size();
            ng_cap = tc.ngram.flat_n ? tc.ngram.flat_n : tc.ngram.nmax * tc.ngram.rb;
        }

        if (snapshot_cache) {
            lock_guard l(snapshot_cache->mu);
            kv_used = snapshot_cache->used;
            kv_cap = snapshot_cache->cap;
        }

        for (auto& cache : xc.dram) {
            lock_guard l(cache->mu);
            ex_cap += cache->cap;
        }

        int host[A::NL] = {}, device[A::NL] = {};
        for (int i = 0; i < A::NL * A::NE; i++)
            device[i / A::NE] += xc.on_gpu[i].load();
        for (auto& cache : xc.dram) {
            lock_guard l(cache->mu);
            for (auto& [key, value] : cache->lru)
                host[key / A::NE] += !xc.on_gpu[key].load();
        }

        string residency = "[";
        if (!dense)
            for (int l = 0; l < A::NL; l++)
                residency += (l ? "," : "") + string("[") + to_string(device[l]) + "," +
                             to_string(xc.full ? A::NE - device[l] : std::min(host[l], A::NE - device[l])) + "]";
        residency += "]";
        return "{\"expert_full\":" + to_string(xc.full) + ",\"expert_used\":" + to_string(xc.dram_bytes()) + ",\"residency\":" + residency +
               ",\"expert_cap\":" + to_string(ex_cap) + ",\"ngram_used\":" + to_string(ng_used) + ",\"ngram_cap\":" + to_string(ng_cap) +
               ",\"ngram_full\":" + to_string(tc.ngram.flat_n != 0) + ",\"ngram_hits\":" + to_string(tc.ngram.hits.load()) +
               ",\"ngram_misses\":" + to_string(tc.ngram.misses.load()) + ",\"snapshot_used\":" + to_string(kv_used) +
               ",\"snapshot_cap\":" + to_string(kv_cap) + "}";
    };

    vector<uint8_t> dfm;   // the package's DFlash2 manifest, if it has one
    if (A::qfn || A::glm)
        tc.model.asset("dflash.manifest.txt", dfm);
    auto hello_frame = [&] {
        // for the UI's KV viewers: slots, KV pages and their tokens, context, KV bytes per token (K and V of the attention
        // layers) and the recurrent state per slot (GDN state and conv tails in f32, the n-gram history)
        const size_t kvtb = dense ? (size_t)dn::NATT * 2 * dn::AKV * dn::AD * kv_bytes(kvt) : A::token_bytes(kvt);
        const size_t st = dense ? (size_t)dn::NGDN * (dn::GV * dn::GD * dn::GD * (sfmt ? 2 : 4) + 3 * dn::QKV * 4) : A::slot_bytes(sfmt, kvt);
        string bounds;
        for (size_t d = 0; d < bnd.size(); d++)
            bounds += (d ? "," : "") + to_string(bnd[d]);
        const string parts = ",\"slots\":" + to_string(slots) + ",\"kv_pages\":" + to_string(kv_pages()) +
                             ",\"kv_page_tokens\":" + to_string(KP) + ",\"ctx\":" + to_string(qfn::CTX) + ",\"native_ctx\":" + to_string(native) +
                             ",\"kv_token_bytes\":" + to_string(kvtb) + ",\"kv_format\":\"" + kv_name(kvt) +
                             "\",\"state_bytes\":" + to_string(st) + ",\"gpus\":" + to_string(ndev) + ",\"bounds\":[" + bounds + "]" +
                             ",\"vision\":" + to_string(vis_on ? venc.max_tok : 0) + ",\"abliteration\":" + to_string(has_edits) +
                             ",\"mtp_streams\":" + to_string(has_mtp || has_df ? mtp_streams() : 0) + ",\"mtp_auto\":" + to_string(auto_depth) + ",\"dflash\":" + to_string(!dfm.empty()) +
                             ",\"model\":\"" +
                             std::filesystem::absolute(manifest).generic_string() + "\"";
        string j = hello_json(mode, parts + image_json + (dreamer && g_mind.ready ? ",\"dream\":true" : "") + memory_info + tensor_info);
        return frame(F_HELLO, j.data(), j.size());
    };

    string hello_now = hello_frame();
    net.hello = [&] {
        lock_guard l(rq_mu);
        string m = spaces.json();
        return hello_now + frame(F_MEM, m.data(), m.size()) + frame(F_CONFIG, cfg_json.data(), cfg_json.size());
    };

    auto publish = [&](bool hello) {   // the settings (and after a reconfiguration the hello) to the front end
        string j = cfg.json(), h = hello ? hello_frame() : string();
        {
            lock_guard l(rq_mu);
            cfg_json = j;
            if (hello)
                hello_now = h;
        }

        if (hello) {
            net.send(F_HELLO, h.data() + 8, h.size() - 8);
            pump.note(F_MEM, spaces.json());
        }

        net.send(F_CONFIG, j.data(), j.size());
    };

    if (!net.start(cfg.s("ipc"))) {
        fprintf(stderr, "cannot open the front end's session %s\n", cfg.s("ipc").c_str());
        return 1;
    }

    string pinning = "not pinned";
    if (!wcpus.empty()) {
        pinning = "last hyperthread, CPU " + to_string(wcpus[0].second) + ", " + to_string(wcpus[1 % wcpus.size()].second) + " ..";
        if (!g_free_cpus.empty())
            pinning += ", the other threads on CPU " + to_string(g_free_cpus[0].second) + ", " + to_string(g_free_cpus[1].second) + " ..";
    }

    printf("flashbang %s: %d GPU(s), %d CPU workers (%s; glue %s); %s\n", mode.c_str(), ndev, workers, pinning.c_str(), g_glue.isa,
           cfg.s("ipc").empty() ? "no front end" : cfg.s("ipc").c_str());
    if (!dense) {
        printf("DRAM caches: experts %s, n-gram rows %d MiB%s; %s; preload %s\n",
               xc.full ? "fully preloaded (no LRU)" : (to_string(expert_dram() >> 20) + " MiB").c_str(), ngram_tab ? ngram_mib() : 0,
               tc.ngram.flat_n ? " (the whole table)" : "", direct ? "direct IO (no OS file cache)" : "buffered IO",
               cfg.s("preload").c_str());
    }

    if (dcpus.size() > 1) {
        for (size_t d = 0; d < dcpus.size(); d++)
            printf("  CPU domain %zu (%s): %d workers on CPUs %d .. %d, the experts e with e mod %zu = %zu\n", d,
                   cfg.s("cpu_domains").c_str(), dworkers[d], dcpus[d].front().second, dcpus[d].back().second, dcpus.size(), d);
    }

    // ---- the weights
    uint32_t next_id = 0;   // step ids
    pump.phase = "reading the weights";
    load_weights(tc, spaces, &io, gpu, ring, pump, next_id++);
    if (image_model) {
        const uint64_t t0 = now_ns();
        pump.phase = "reading the image model";
        pump.during([&] { image_model->place(image_space, image_host); });
        printf("loaded the image model in %.2f s\n", (now_ns() - t0) / 1e9);
        pump.note(F_MEM, spaces.json());
    }

    if (!dense && xc.full) {
        const uint64_t t0 = now_ns();
        const uint32_t id = next_id++;
        pump.phase = "reading every expert into RAM";
        pump.during([&] { xc.preload_all(spaces, dcpus, id, io.pool->row0, io.workers); });
        printf("preloaded all experts: %.2f GiB in %.2f s; no expert DRAM cache\n", xc.dram_bytes() / 1073741824.0, (now_ns() - t0) / 1e9);
        pump.note(F_MEM, spaces.json());
    }
    if (spark) {   // DSpark's experts: every one in DRAM
        const uint64_t t0 = now_ns();
        const uint32_t id = next_id++;
        pump.during([&] { dxc.preload_all(spaces, dcpus, id, io.pool->row0, io.workers); });
        printf("DSpark: preloaded its experts, %.2f GiB in %.2f s\n", dxc.dram_bytes() / 1073741824.0, (now_ns() - t0) / 1e9);
    }

    // the resident experts: from preloaded DRAM or their files through the ring
    if (!dense) {
        pump.phase = "uploading experts to the GPUs";
        Step* s = xc.plan_load(&io, gpu, ring, next_id++, ring_ch);
        double sec = 0;
        if (!s->jobs.empty()) {
            submit(s);
            pump.wait_for(s);
            sec = (pump.account(s) - s->t0) / 1e9;
        }

        delete s;
        size_t n = 0;
        for (int d = 0; d < ndev; d++)
            n += xc.bytes_on(d);
        printf("uploaded %d experts, %.2f GiB in %.2f s (%.2f GB/s), verify %s\n", xc.resident(), n / 1073741824.0, sec,
               sec ? n / sec / 1e9 : 0, xc.verify() ? "FAILED" : "ok");
        if (spark) {
            Step* sd = dxc.plan_load(&io, gpu, ring, next_id++, ring_ch);
            if (!sd->jobs.empty()) {
                submit(sd);
                pump.wait_for(sd);
                pump.account(sd);
            }

            delete sd;
        }
        for (int d = 0; d < ndev; d++)
            printf("  GPU%d: %.2f GiB of experts (cap %.2f GiB)\n", gpu_no(d), xc.bytes_on(d) / 1073741824.0, cap[d] / 1073741824.0);
    }

    loading->release();
    ring.clear();

    // preload: each domain's CPU experts into its cache (its own CPUs read them, so the memory is local), the n-gram table
    // when its cache holds all of it (read by threads over all the workers' CPUs: interleaved); `wait` blocks here
    if (!dense && cfg.s("preload") != "off" && (!xc.full || tc.ngram.flat_n)) {
        const bool bg = cfg.s("preload") == "background" && !xc.upload;
        const uint64_t t0 = now_ns();
        vector<thread> pre = xc.preload(dcpus, bg);
        if (tc.ngram.flat_n) {
            const fbr::Tensor* tab = &tc.model.get("per_layer_token_embd.weight");
            auto next = make_shared<atomic<size_t>>(0);
            for (auto& t : spawn(8, wcpus, bg, [&tc, tab, next](int) {
                     while (tc.ngram.load_flat((*next)++, [tab](size_t o, size_t n, void* d) { return tab->read(o, n, d); })) {
                     }
                 }))
                pre.push_back(std::move(t));
        }

        auto done = [&xc, &tc, t0] {
            const string table = tc.ngram.flat_n ? ", the n-gram table (" + to_string(tc.ngram.flat_n >> 30) + " GiB)" : "";
            printf("preloaded %.1f GiB of cached experts%s in %.1f s\n", xc.full ? 0.0 : xc.dram_bytes() / 1073741824.0, table.c_str(),
                   (now_ns() - t0) / 1e9);
            fflush(stdout);
        };

        if (bg) {
            thread([pre = std::move(pre), done]() mutable {
                for (auto& t : pre)
                    t.join();
                done();
            }).detach();
        } else {
            pump.phase = "reading the CPU's experts into RAM";
            pump.during([&] {
                for (auto& t : pre)
                    t.join();
            });
            done();
        }
    }

    // ---- the stages of each wave, [wave][GPU]; wave 0's Models own the sequence state
    pump.phase = "preparing the GPUs";
    vector<unique_ptr<typename A::Model>> stages;
    vector<typename A::Pipe> pipes(waves);
    vector<unique_ptr<dn::Model>> dstages;   // the same for a dense model
    vector<dn::Pipe> dpipes(waves);
    pump.during([&] {   // a second or so: QFN's draft head is requantized here
        for (int w = 0; w < waves && dense; w++) {
            dpipes[w].wave = w;
            dpipes[w].residual = cfg.choice("residual_format");
            for (int d = 0; d < ndev; d++) {
                dstages.push_back(make_unique<dn::Model>(tc, gpu[d], &cpu, bnd[d], bnd[d + 1], slots));
                dn::Model& m = *dstages.back();
                m.npage = kv_pages();
                m.kvt = kvt;
                m.sfmt = sfmt;
                m.n2 = n2;
                m.has_mtp = has_mtp;
                m.dvoc = dvoc;
                m.init(vram[d], ss[d], pinned, w ? dpipes[0].stages[d] : nullptr);
                m.graph_max = graph_max;
                m.graphs.memory = &graph_memory[d];
                dpipes[w].stages.push_back(&m);
            }
        }

        for (int w = 0; w < waves && !dense; w++) {
            pipes[w].wave = w;
            pipes[w].residual = cfg.choice("residual_format");
            for (int d = 0; d < ndev; d++) {
                stages.push_back(make_unique<typename A::Model>(tc, gpu[d], &cpu, &xc, bnd[d], bnd[d + 1], slots));
                auto& m = *stages.back();
                m.npage = kv_pages();
                m.kvt = kvt;
                m.sfmt = sfmt;
                m.n2 = n2;
                m.has_mtp = has_mtp;
                m.dvoc = dvoc;
                if constexpr (A::dsf)
                    m.dxc = &dxc;
                m.init(vram[d], ss[d], pinned, w ? pipes[0].stages[d] : nullptr);
                if constexpr (A::qfn)
                    if (xc.upload) {
                        m.expert_space = spaces.add(gpu_name(d) + " wave " + to_string(w) + " expert staging", -1, 0);
                        m.cache_buffers();
                    }

                m.graph_max = graph_max;
                m.graphs.memory = &graph_memory[d];
                pipes[w].stages.push_back(&m);
            }
        }
        if constexpr (A::m5n) {
            if (vis_stream && !pipes.empty() && venc.dev < (int)pipes[0].stages.size()) {
                auto* st0 = pipes[0].stages[venc.dev];
                venc.set_scratch(st0->scratch_ptr, st0->scratch_len);
                printf("vision: borrowing %.0f MiB idle %s wave 0 scratch (max image needs %.0f MiB)\n",
                       st0->scratch_len / 1048576.0, gpu_name(venc.dev).c_str(), venc.stream_bytes() / 1048576.0);
            }
        }
    });

    auto logits_of = [&](int w) {   // wave w's logits in host memory
        return dense ? (const float*)dpipes[w].last().hlogits : (const float*)pipes[w].last().hlogits;
    };

    pump.note(F_MEM, spaces.json());
    {
        const size_t kvtb = dense ? (size_t)dn::NATT * 2 * dn::AKV * dn::AD * kv_bytes(kvt) : A::token_bytes(kvt);
        const size_t pgb = kvtb * KP + (dense ? 0 : A::page_extra());   // a page: K and V (DSF: latents), QFN's indexer keys
        printf("KV cache: %d pages of %d tokens, %.0f MiB over the GPUs\n", kv_pages(), KP,
               (double)pgb * kv_pages() / 1048576.0);
    }

    // ---- KV snapshots (rt/kvstore.h), serving only, in layer order so they restore under any split: a slot's state
    // (GDN states, conv tails, the n-gram history) and a page's first rows (K and V rows of each attention layer, the
    // MTP layer's, each attention layer's indexer page, whole), each stage's pieces of wave 0's state at their offsets
    kvs::Store kv;
    snapshot_cache = &kv.dram;
    auto kv_state = [&](auto& st0, int slot, int sbuf, uint8_t* h, vector<kvs::Piece>* ps) -> size_t {
        using M = std::remove_pointer_t<std::decay_t<decltype(st0[0])>>;
        if constexpr (requires(M * x) { x->ring; })   // DSF: window rings and compressor tails
            return M::snap_state(st0, slot, h, ps);
        else if constexpr (std::is_same_v<M, glm::Model> || std::is_same_v<M, m5n::Model>)   // GLM: its KDA states and conv tails, the DFlash2 ring; M5N's GDP states and tails
            return M::snap_state(st0, slot, sbuf, h, ps);
        else {
        const size_t sb = sfmt ? 2 : 4, ng = M::gdn_before(M::NLAY);
        const size_t oC = ng * M::SW * sb;       // the offsets of the conv tails, the n-gram history
        const size_t oP = oC + ng * M::CW * 4;
        size_t rb = 0;                           // after them, a drafting slot's DFlash2 context ring
        if constexpr (requires(M * x) { x->df; })
            rb = qfn::dflash ? M::Df::RB : 0;
        for (M* m : st0) {
            if (!ps)
                continue;

            const int dev = m->g->device, g0 = M::gdn_before(m->l0);
            size_t b = slot;   // the current buffer
            if constexpr (requires(M * x) { x->nbuf; })
                b = sbuf_first(slot, m->n2, m->nc(), m->nbuf) + sbuf % sbuf_count(slot, m->n2, m->nc(), m->nbuf);
            ps->push_back({ dev, (uint8_t*)m->S + b * m->sS * sb, m->sS * sb, h + g0 * M::SW * sb });
            ps->push_back({ dev, (uint8_t*)(m->ctail + b * m->sC), m->sC * 4, h + oC + g0 * M::CW * 4 });
            if constexpr (M::PB > 0)
                if (m->sP)
                    ps->push_back({ dev, (uint8_t*)(m->phist + b * m->sP), m->sP * 4, h + oP });
            if constexpr (requires(M * x) { x->df; })
                if (m->df.ring && slot < m->n2)
                    ps->push_back({ dev, (uint8_t*)m->df.ring + slot * rb, rb, h + oP + M::PB });
        }

        return oP + M::PB + rb;
        }
    };

    auto kv_page = [&](auto& st0, int page, int rows, uint8_t* h, vector<kvs::Piece>* ps) -> size_t {
        using M = std::remove_pointer_t<std::decay_t<decltype(st0[0])>>;
        if constexpr (requires(M * x) { x->ring; } || std::is_same_v<M, glm::Model> || std::is_same_v<M, m5n::Model>)   // DSF, GLM, M5N: each layer's rows, whole
            return M::snap_page(st0, page, h, ps);
        else {
        const size_t kb = kv_bytes(kvt), row = (size_t)rows * M::KVW * kb;   // one layer's K (or V) rows
        const size_t na = M::att_before(M::NLAY);
        bool mtp = false;
        for (M* m : st0)
            mtp |= m->has_mtp && m->Km;
        constexpr bool idx = requires(M * x) { x->Ic; };   // QFN's indexer pages
        const size_t oM = na * 2 * row, oI = oM + (mtp ? 2 * row : 0), ib = (size_t)IPAGE * 4;
        for (M* m : st0) {
            if (!ps)
                continue;

            const int dev = m->g->device, a0 = M::att_before(m->l0), nat = M::att_before(m->l1) - a0;
            for (int v = 0; v < 2; v++) {
                for (int i = 0; i < nat; i++)
                    ps->push_back({ dev, (uint8_t*)(v ? m->Vc : m->Kc) + ((size_t)i * m->npage + page) * m->sKV * kb, row,
                                    h + ((size_t)(a0 + i) * 2 + v) * row });
                if (m->has_mtp && m->Km)
                    ps->push_back({ dev, (uint8_t*)(v ? m->Vm : m->Km) + (size_t)page * m->sKm * kb, row, h + oM + v * row });
            }

            if constexpr (idx)
                for (int i = 0; i < nat; i++)
                    ps->push_back({ dev, (uint8_t*)(m->Ic + ((size_t)i * m->npage + page) * IPAGE), ib, h + oI + (a0 + i) * ib });
        }

        return oI + (idx ? na * ib : 0);
        }
    };

    auto kv_fp = [&] {   // what a snapshot must match: the model, the state and KV formats, the MTP layer, the layout
        const string s = manifest + "|" + (dense ? "dense" : A::qfn ? "qfn+indexer+rope" : A::dsf ? "dsf+tails4" : A::glm ? "glm+kda+pools+ring3k" : A::m5n ? "m5n+gdp3+mqa+idx" : "ink+rings16") + "|" + kv_name(kvt) + "|" + cfg.s("state_format") +
                         "|" + (has_mtp ? "mtp-prefill" : "") + (has_df ? "|dflash2-ring" : "") + "|yarn:" + to_string(yarn_factor) + ":" + to_string(yarn_original) +
                         "|pages";
        uint64_t h = 1469598103934665603ull;
        for (unsigned char c : s)
            h = (h ^ c) * 1099511628211ull;
        return h;
    };

    auto kv_sizes = [&] {   // the DRAM caches' live settings
        kv.dram.set_cap(kv_dram());
        kv.days = cfg.i("kv_disk_days");
        kv.gib = cfg.i("kv_disk_gib");
        if (!xc.dram.empty())
            xc.set_dram(expert_dram());
    };

    if (mode == "serve" || mode == "bench") {   // snapshots in serve; parking in both
        kv.on = mode == "serve";
        kv.direct = direct;
        kv.dir = cfg.s("kv_dir").empty() ? (std::filesystem::temp_directory_path() / "flashbang-kv").string() : cfg.s("kv_dir");
        kv.fp = kv_fp();
        kv.ctx = qfn::CTX;
        kv.kp = KP;
        kv.row = kv_row;
        if (dense)
            kv.settle = [&](int slot, int sbuf, const vector<cudaStream_t>& st) {
                for (auto* m : dpipes[0].stages) {
                    cudaSetDevice(m->g->device);
                    m->settle(slot, sbuf, st[m->g->device]);
                }
            };
        kv.state = [&](int slot, int sbuf, uint8_t* h, vector<kvs::Piece>* ps) {
            return dense ? kv_state(dpipes[0].stages, slot, sbuf, h, ps) : kv_state(pipes[0].stages, slot, sbuf, h, ps);
        };
        kv.page = [&](int page, int rows, uint8_t* h, vector<kvs::Piece>* ps) {
            return dense ? kv_page(dpipes[0].stages, page, rows, h, ps) : kv_page(pipes[0].stages, page, rows, h, ps);
        };

        kv.wake = [] { g_inbox.wake(); };
        kv_sizes();
        kv.start(ndev);
        auto* staging = spaces.add("KV snapshot staging", -1, 0);
        {
            lock_guard l(staging->mu);
            staging->cap = staging->used = kv.pin_n;
            staging->parts["snapshot transfer window"] = kv.pin_n;
        }

        pump.note(F_MEM, spaces.json());
    }

    vector<shared_ptr<kvs::Task>> held;        // finished streams' snapshots being copied out: their slots come back after
    uint64_t n_park = 0, n_kept = 0, n_back = 0;   // parks; an unpark's pages still in VRAM, of all it brought back
    auto kv_worth = [&](const qfn::Seq* q) {   // a snapshot of q's tokens is worth taking
        const int mn = cfg.i("kv_min_tokens");
        return kv.on && mn > 0 && q->cache_ends && (int)q->toks.size() >= mn &&
               !kv.has(kv.key(q->keyed(q->toks).data(), (int)q->toks.size()));
    };

    // ---- the benchmark modes that exit here
    if (mode == "kbench") {
        if constexpr (A::qfn)
            kbench(pipes, ka);
        fflush(stdout);
        std::_Exit(0);
    }

    auto prepare_graphs = [&] {
        const uint64_t t0 = now_ns();
        Step* s = new Step;
        s->t0 = t0;
        s->id = next_id++;
        for (int d = 0; d < ndev; d++) {
            Job* j = add_job(s, gpu[d], K_LOAD, -1);
            j->gpu = [&, d](Job&, void* stream) {
                const auto st = (cudaStream_t)stream;
                size_t before, after, total, plans = 0;
                CK(cudaMemGetInfo(&before, &total));

                // Two events per GPU job, retained until its entire wave step retires.
                size_t jobs = (dense ? 1 : 5) * (bnd[d + 1] - bnd[d]) + 16;
                if (!dense)
                    for (int l = bnd[d]; l < bnd[d + 1]; l++) {
                        if (!xc.uploads(l, l + 1))
                            continue;

                        const auto& y = xc.L[l];
                        const size_t batch = std::min(y.ex.size(), A::XC::CH / y.bytes);
                        jobs += 3 * ((A::NE - y.ex.size() + batch - 1) / batch);
                    }
                gpu[d]->reserve_events(2 * (waves * jobs + TensorCache::K));

                // Give every wave the common small shapes before spending remaining VRAM on larger ones.
                for (int T = 1; T <= std::min(graph_max, TMAX); T++)
                    for (int w = 0; w < waves; w++) {
                        if (dense)
                            dpipes[w].stages[d]->prepare_graphs(T, st);
                        else
                            pipes[w].stages[d]->prepare_graphs(T, st);
                    }
                for (int w = 0; w < waves; w++)
                    plans += dense ? dpipes[w].stages[d]->graphs.plans.size() : pipes[w].stages[d]->graphs.plans.size();
                auto& gm = graph_memory[d];
                gm.sealed = true;
                CK(cudaMemGetInfo(&after, &total));
                gm.free_at_init = after;
                {
                    lock_guard lock(gm.space->mu);
                    gm.space->cap = gm.space->used = before > after ? before - after : 0;
                    gm.space->parts["observed graph/driver growth"] = gm.space->used;
                }

                gm.changed = true;
                printf("graphs: GPU%d prepared %zu plans, %zu executables, %zu events, %.1f MiB observed growth, %.1f MiB free; admission "
                       "sealed%s\n",
                       gpu_no(d), plans, gm.captured, gpu[d]->event_count.load(), gm.space->used / 1048576.0, after / 1048576.0,
                       gm.blocked ? " (VRAM limited)" : "");
            };
        }

        submit(s);
        pump.wait_for(s);
        pump.account(s);
        delete s;
        printf("graphs: preparation %.2f s\n", (now_ns() - t0) / 1e9);
        fflush(stdout);
        pump.note(F_MEM, spaces.json());
    };

    prepare_graphs();

    // ---- planning and launching steps

    // decode steps' latency (plan to finish) as a + b rows: least squares over the last hundred or so (decayed), a step
    // counting three times the fit's prediction at most (one held up by something else moves it little); until the
    // rows have varied, b is a fifth of a row's share (drafts get tried, and measured)
    struct Fit {
        double n = 0, x = 0, y = 0, xx = 0, xy = 0;
        void add(double r, double t) {
            const double k = 0.99;
            n = n * k + 1;
            x = x * k + r;
            y = y * k + t;
            xx = xx * k + r * r;
            xy = xy * k + r * t;
        }
        double det() const { return n * xx - x * x; }
        double b() const {
            if (n < 1)
                return 0;
            const double hi = 0.5 * y / std::max(x, 1.0);
            if (det() <= 0.25 * n * n)
                return 0.2 * y / std::max(x, 1.0);
            return std::clamp((n * xy - x * y) / det(), 0.0, hi);
        }
        double a() const { return n < 1 ? 1 : std::max(0.0, (y - b() * x) / n); }
    } vcost;

    // a dense model's by its rows, which its GEMM's row tiles make a stair (a 3090, 27B Q4: 25 ms for 1, 46 for 5, 48 for 8, 76
    // for 32): the average of the latest steps of each count, a line between the counts seen, flat past them (so more get tried)
    struct RowCost {
        double ms[dn::LMAX + 1] = {};
        void add(int r, double t) {
            if (r <= dn::LMAX)
                ms[r] = ms[r] ? 0.9 * ms[r] + 0.1 * std::min(t, 2 * ms[r]) : t;
        }
        double at(int r) const {
            int lo = std::min(r, dn::LMAX), hi = lo;
            while (lo > 0 && !ms[lo])
                lo--;
            while (hi < dn::LMAX && !ms[hi])
                hi++;
            if (!lo || !ms[hi])
                return std::max(1.0, ms[lo ? lo : hi]);
            return hi == lo ? ms[lo] : ms[lo] + (ms[hi] - ms[lo]) * (r - lo) / (hi - lo);
        }
    } rcost;

    // whether DSpark's draft pass pays (DSF, INK): per decoding sequence, g the chance-weighted drafts a step verifies (what
    // it expects to keep) and k their number, averaged; d the pass's time. A wave of n runs it while (n + n g) /
    // (a + b n (1 + k) + d) > n / (a + b n); when it does not, one pass in 64 refreshes g and k
    struct SparkGate {
        double g = 1, k = 1, d = 0;
        uint64_t off = 0;
    } sgate;
    static const bool df_dump = getenv("FB_DFLASH_DUMP");   // (its writes would turn the drafts off)
    auto spark_pays = [&](int n) {
        if (!(A::dsf || A::ink || has_df) || !n || df_dump)
            return true;
        const double a = vcost.a(), b = vcost.b(), all = n * (1 + sgate.k);   // its rows with the drafts
        if (n * (1 + sgate.g) / ((dense ? rcost.at((int)std::lround(all)) : a + b * all) + sgate.d) > n / (dense ? rcost.at(n) : a + b * n)) {
            sgate.off = 0;
            return true;
        }
        return ++sgate.off % 64 == 0;
    };

    // an MTP chain's drafts are verified, and the chain runs, only in a chain slot (a dense model: any drafting slot)
    // while at most mtp_chain_streams of the nact streams run
    auto chains = [&](const qfn::Seq* q, size_t nact) { return (int)nact <= qfn::mtp_chain && q->slot < (dense ? n2 : std::min(n2, qfn::mtp_chain)); };

    // copied drafts (rt/copy.h) in place of a sequence's drafter's where they are expected to bring more tokens a
    // millisecond, in a step of m sequences like it that costs a + b rows (vcost): (1 + the chances of the drafts it
    // verifies) / (a / m + b (1 + drafts)), with as many copied drafts as pay best (one at least) and the planner's
    // choice of DFlash2's; MTP's all verified, each at how often its first would stand (macc). Only the first copied
    // draft where no chain runs (not a chain slot, more than mtp_chain_streams of the nact streams) or with a chain's
    // limits (a reasoning budget, penalties)
    qfn::CopyCal ccal;
    double macc = 0.7;
    auto copy_drafts = [&](qfn::Seq* q, int m, size_t nact) {
        vector<int>& cd = q->found;
        const bool chain = chains(q, nact) && q->think < 0 && q->close.empty() && !q->smp.presence && !q->smp.frequency;
        const int len = q->cidx.find(q->toks, q->next, chain ? qfn::copy_depth : 1, cd);
        if (!len)
            return;
        const double a = vcost.a() / std::max(m, 1), c = vcost.b();
        auto rate = [&](auto&& p, int n, int lo) {   // tokens a ms of the best of its first lo .. n drafts (p(i): the i-th's chance)
            double best = 0, s = 1;
            for (int k = 0; k <= n; k++) {
                s += k ? p(k - 1) : 0;
                if (k >= lo)
                    best = std::max(best, s / (a + c * (k + 1)));
            }
            return best;
        };
        const int b = q->fbin = qfn::copy_bin(len, cd[0] == q->draft);
        vector<float> st;
        double s = 1;
        for (int i = 0; i < (int)cd.size(); i++)
            st.push_back((float)(s *= ccal.at(b, i)));
        const int nm = q->stand.empty() ? 1 + (int)q->more.size() : (int)q->stand.size();
        const double model = q->stand.empty() ? rate([&](int i) { return std::pow(macc, i + 1); }, nm, nm)
                                              : rate([&](int i) { return (double)q->stand[i]; }, nm, 0);
        if (rate([&](int i) { return (double)st[i]; }, (int)st.size(), 1) <= model)
            return;
        q->draft = cd[0];
        q->more.assign(cd.begin() + 1, cd.end());
        q->stand = std::move(st);
        q->cbin = b;
    };

    // the next step of wave w: one token per decoding sequence, then prompt chunks, up to TMAX tokens; with decoding
    // sequences in the step, at most prefill_budget prompt tokens (a long prompt then does not stall them, nor through
    // the stage-0 gate the other wave). Only positions its KV pages hold: a sequence with its pages full is at a page
    // boundary, where it gets another page or is parked (serve) before it runs again
    auto build = [&](int w, const vector<qfn::Seq*>& act, bool sample) {
        auto segs = make_shared<vector<qfn::Seg>>();
        int T = 0, nl = 0;   // tokens, logit rows
        auto add = [&](qfn::Seq* q, vector<int> tk, int nlog, bool prompt) {
            T += (int)tk.size();
            nl += nlog;
            segs->push_back({ q, std::move(tk), nlog, 0, -1, sample && nlog > 0, q->fresh, prompt });
            segs->back().chain_ok = chains(q, act.size());
            q->fresh = false;
        };

        auto decodes = [&](const qfn::Seq* q) {
            return q->wave == w && !q->fly && !q->kv && !q->vis_wait() && q->pending.empty() && q->next >= 0;
        };

        // drafts with their chances to stand (DSpark's, DFlash2's, copied): the wave's, in order of that chance, each
        // while it raises the expected tokens a second of a step that costs a + b rows (vcost; a dense model: the number of
        // them that does most, by the measured time of each row count, rcost)
        std::unordered_map<const qfn::Seq*, int> verify;
        if (sample && (A::dsf || A::ink || has_df || qfn::copy_depth)) {
            vector<pair<float, const qfn::Seq*>> cand;
            double tok = 0;
            for (const qfn::Seq* q : act)
                if (decodes(q)) {
                    tok++;
                    const size_t cap = (A::qfn || A::glm || A::m5n) && !chains(q, act.size()) ? 1 : q->stand.size();   // (QFN, GLM: their state buffers)
                    if (q->draft >= 0)
                        for (size_t i = 0; i < std::min(cap, q->stand.size()); i++)
                            cand.push_back({ q->stand[i], q });
                }
            std::stable_sort(cand.begin(), cand.end(), [](auto& x, auto& y) { return x.first > y.first; });
            const double a = vcost.a(), b = vcost.b(), n = tok;
            double rows = tok;
            size_t take = 0;   // dense: the drafts that make the most of the step's time and the draft pass's
            if (dense) {
                double sum = tok, best = tok / (rcost.at((int)tok) + sgate.d);
                for (size_t k = 1; k <= cand.size() && n + k <= LMAX; k++) {
                    sum += cand[k - 1].first;
                    if (const double r = sum / (rcost.at((int)(n + k)) + sgate.d); r > best)
                        best = r, take = k;
                }
            }
            for (auto& [p, q] : cand) {
                if (dense ? (size_t)(rows - n) >= take : p * (a + b * rows) <= b * tok)
                    break;
                verify[q]++;
                tok += p;
                rows++;
            }
            if (!cand.empty() && n > 0) {   // what this step's drafts are worth (SparkGate)
                sgate.g = 0.9 * sgate.g + 0.1 * (tok - n) / n;
                sgate.k = 0.9 * sgate.k + 0.1 * (rows - n) / n;
            }
        }

        for (qfn::Seq* q : act) {
            if (!decodes(q) || T + 2 > TMAX || nl + 2 > LMAX)
                continue;

            const size_t room = q->pages.size() * KP;   // the positions its pages hold
            if (q->toks.size() >= room)
                continue;

            const int nmore = chains(q, act.size()) ? (int)q->more.size() : 0;   // drafts to verify
            int nv = q->stand.empty() ? 1 + nmore : verify.count(q) ? verify[q] : 0;
            if (A::qfn || A::glm || A::m5n)   // (DFlash2's: no more than its state buffers hold)
                nv = std::min(nv, 1 + nmore);
            const bool draft = sample && q->draft >= 0 && nv > 0 && q->mtp_ok && q->slot < n2 && (int)act.size() <= mtp_streams() &&
                               q->toks.size() + 3 <= (size_t)qfn::CTX && q->toks.size() + 2 <= room;
            if (draft) {
                vector<int> tk{ q->next, q->draft };
                for (int d : q->more) {   // the chain's further drafts, while the step, the pages and the context hold them
                    const size_t n = tk.size() + 1;
                    if ((int)tk.size() > nv)
                        break;
                    if (T + (int)n > TMAX || nl + (int)n > LMAX || q->toks.size() + n > room || q->toks.size() + n + 1 > (size_t)qfn::CTX)
                        break;
                    tk.push_back(d);
                }

                const int n = (int)tk.size();
                add(q, std::move(tk), n, false);
                segs->back().draft = q->draft;
                segs->back().cbin = q->cbin;
            } else {
                add(q, { q->next }, 1, false);
            }
        }

        int cap = T ? std::min(TMAX, T + prefill_budget) : TMAX;
        if constexpr (A::m5n) {
            if (!T && !dense && ndev == 1 && !pipes.empty()) {
                const int sc = pipes[w].stages[0]->super_max_tokens();
                if (sc > cap)
                    cap = sc;
            }
        }
        for (qfn::Seq* q : act) {
            if (q->wave != w || q->fly || q->kv || q->vis_wait() || q->pending.empty() || T >= cap || nl >= LMAX ||
                (int)segs->size() >= LMAX)
                continue;
            const int room = (int)(q->pages.size() * KP - q->toks.size());
            if (room <= 0)
                continue;

            const int eff_cap = T == 0 ? cap : TMAX;
            if (T >= eff_cap)
                break;
            int n = std::min({ (int)q->pending.size(), eff_cap - T, room });
            for (int k : q->keep)   // a chunk ends at a cache point
                if (k > (int)q->toks.size()) {
                    n = std::min(n, k - (int)q->toks.size());
                    break;
                }
            vector<int> tk(q->pending.begin(), q->pending.begin() + n);
            q->pending.erase(q->pending.begin(), q->pending.begin() + n);
            add(q, std::move(tk), q->pending.empty() ? 1 : 0, true);
            if (!q->pending.empty())
                segs->back().follow = q->pending.front();
            if (n > TMAX)
                break;   // super-batch prefill runs as a single segment
        }

        return segs;
    };

    struct Flight {   // a wave's step in flight
        Step* s = nullptr;
        shared_ptr<vector<qfn::Seg>> segs;
        shared_ptr<qfn::Chain> sig;   // a prompt chunk can follow it (that sequence's chain)
    };

    vector<Flight> fl(waves);
    vector<Step*> retired;   // finished steps not yet freed (after the next launch: off the critical path)
    auto launch = [&](int w, shared_ptr<vector<qfn::Seg>> segs, shared_ptr<qfn::Chain> after = {}) {
        const uint64_t p0 = now_ns();
        shared_ptr<qfn::Chain> sig;   // a sequence's chain is its latest step's (none: nothing may follow it yet)
        for (auto& g : *segs) {
            qfn::Seq* q = g.sq;
            const int end = (int)(q->toks.size() + q->ahead.size() + g.tok.size());
            const bool can = !dense && cfg.i("prefill_overlap") > 1 && !sig && g.prompt && !q->pending.empty() &&
                             !std::binary_search(q->keep.begin(), q->keep.end(), end);
            q->chain = can ? sig = make_shared<qfn::Chain>() : nullptr;
        }

        // the MTP pass only while drafting pays (light load); a QFN sequence that misses one never drafts again (DSF's
        // window latents and DFlash2's context run in every step; DFlash2: a sequence outside the drafting slots, whose
        // rows reach no ring, never drafts again, nor do its snapshots)
        int ndec = 0;
        for (auto& g : *segs)
            ndec += g.sample && !g.prompt;
        const bool mtp = (has_mtp || has_df) && pump.active <= mtp_streams() && spark_pays(ndec);
        for (auto& g : *segs)
            if ((A::qfn || A::glm || A::m5n) && (has_df ? g.sq->slot >= n2 : !mtp))
                g.sq->mtp_ok = false;

        Step* s = fl[w].s = dense ? dpipes[w].plan(segs, next_id++, mtp) : pipes[w].plan(segs, next_id++, mtp, after, sig);
        fl[w].segs = segs;
        fl[w].sig = sig;
        for (auto& g : *segs) {
            g.sq->fly++;
            if (g.prompt)
                g.sq->ahead.insert(g.sq->ahead.end(), g.tok.begin(), g.tok.end());
        }
        string js = "{\"id\":" + to_string(s->id) + ",\"w\":" + to_string(w) + ",\"t\":" + to_string(s->t0) +
                    ",\"T\":" + to_string(s->tokens) + ",\"pre\":" + to_string(s->prefill) + ",\"seg\":[";
        for (size_t i = 0; i < segs->size(); i++) {
            const qfn::Seg& g = (*segs)[i];
            js += (i ? ",[" : "[") + to_string(g.sq->slot) + "," + to_string(g.sq->id) + "," + to_string(g.tok.size()) + "," +
                  to_string(g.p0) + "," + (g.prompt ? "1]" : "0]");
        }

        pump.note(F_STEP, js + "]}");
        submit(s);
        pump.open_span(s);
        g_tel.emit({ p0, now_ns(), s->id, 0, (uint16_t)pump.crow, K_PLAN, (uint8_t)w, -1, 0 });
    };

    // admit / reset (prefilled again after a reconfiguration) / resume (back from a park): a = prompt tokens to run, b =
    // max new; done / park (left VRAM at a page boundary): a = generated, b = reason (0 for a park)
    auto seq_note = [&](const char* ev, const qfn::Seq* q, int a, int b) {
        char js[256];
        const bool in = ev[0] == 'a' || ev[0] == 'r';
        snprintf(js, sizeof(js), "{\"ev\":\"%s\",\"id\":%u,\"slot\":%d,\"w\":%d,\"%s\":%d,\"%s\":%d,\"t\":%llu}", ev, q->id, q->slot,
                 q->wave, in ? "prompt" : "gen", a, in ? "max" : "reason", b, (unsigned long long)now_ns());
        pump.note(F_SEQ, js);
    };

    // pages as a JSON list
    auto page_list = [](const vector<int>& pages) {
        string j = "[";
        for (size_t i = 0; i < pages.size(); i++)
            j += (i ? "," : "") + to_string(pages[i]);
        return j + "]";
    };

    // a copy of a slot's first n tokens (its state and their KV pages), for the UI: out a save or a park, in a restore or
    // an unpark; state 0 queued, 1 done, 2 failed; the pages it moves (not those stored before, or still in VRAM)
    auto kv_note = [&](const kvs::Task& t, int state) {
        char js[160];
        snprintf(js, sizeof(js), "{\"ev\":\"kv\",\"dir\":\"%s\",\"park\":%d,\"slot\":%d,\"n\":%zu,\"state\":%d,\"t\":%llu,\"pages\":",
                 t.save ? "out" : "in", t.park ? 1 : 0, t.slot, t.tok.size(), state, (unsigned long long)now_ns());
        pump.note(F_SEQ, js + page_list(t.moved) + "}");
    };

    // a sequence's KV pages, for the UI: after it gets or grows them, and (empty) when it lets them go
    auto pages_note = [&](const qfn::Seq* q) {
        char js[128];
        snprintf(js, sizeof(js), "{\"ev\":\"pages\",\"id\":%u,\"slot\":%d,\"w\":%d,\"pages\":", q->id, q->slot, q->wave);
        pump.note(F_SEQ, js + page_list(q->pages) + "}");
    };

    auto in_stage0 = [&] {   // waves with a step in the first GPU's layers
        int n = 0;
        for (auto& f : fl)
            n += ndev > 1 && f.s && !f.s->past0;
        return n;
    };

    int stage0_waves = cfg.i("stage0_waves");

    // QFN with automatic waves: while the CPU has little to do for them the decoding sequences share one wave a GPU (a step
    // reads each weight once for all of them) and the other waves are for prompts; where its experts leave gaps, every wave
    // fills them. cpu_rows: a decoding sequence's routings a layer and step that the CPU computes, the latest steps' mean
    const bool adapt = A::qfn && !dense && cfg.i("waves") <= 0 && waves > ndev && !xc.upload;
    double cpu_rows = -1;
    bool few = false, prompting = false;   // few: one wave a GPU; prompting: some wave has a prompt
    auto stage0_most = [&] { return stage0_waves > 0 ? stage0_waves : few && !prompting ? 1 : (waves + ndev - 1) / ndev; };
    vector<uint64_t> t_idle(waves, 0);   // when each wave's last step ended: the longest idle goes next

    // a step done: its accounting, and its segments' tokens into their sequences; returns its wave (its segments stay in
    // fl[w].segs until the caller is done with them)
    Step* pstep = nullptr;     // the expert promotions in flight
    uint32_t promo_fence = 0;  // their freed slots wait for the steps up to this id
    auto kept = [](const qfn::Seg& g) {   // the kept rows' samples (a dense model's step: out, out2)
        vector<int> o = g.outs;
        if (o.empty()) {
            o.push_back(g.out);
            if (g.acc == 2)
                o.push_back(g.out2);
        }
        return o;
    };
    auto finish = [&](Step* s, bool defer = false) {
        const int w = s->wave;
        if (!s->prefill && s->tokens > 0) {
            const double t = (now_ns() - s->t0 - s->mtp_ns) / 1e6;
            vcost.add(s->tokens, vcost.n >= 10 ? std::min(t, 3 * (vcost.a() + vcost.b() * s->tokens)) : t);
            if (dense)
                rcost.add(s->tokens, t);
            if (qfn::copy_depth)
                ccal.age();
            const double r = (double)s->cpu_rows / A::NL / fl[w].segs->size();
            cpu_rows = cpu_rows < 0 ? r : 0.95 * cpu_rows + 0.05 * r;
        }
        if (s->mtp_ns)
            sgate.d = sgate.d ? 0.9 * sgate.d + 0.1 * s->mtp_ns / 1e6 : s->mtp_ns / 1e6;
        pump.account(s);
        if (defer)
            retired.push_back(s);
        else
            delete s;
        fl[w].s = nullptr;
        t_idle[w] = now_ns();
        for (auto& g : *fl[w].segs) {
            const int n = g.draft >= 0 ? g.acc : (int)g.tok.size();
            g.sq->fly--;
            if (g.prompt)
                g.sq->ahead.erase(g.sq->ahead.begin(), g.sq->ahead.begin() + n);
            if (fl[w].sig && g.sq->chain == fl[w].sig)
                g.sq->chain.reset();
            g.sq->toks.insert(g.sq->toks.end(), g.tok.begin(), g.tok.begin() + n);
            if (g.draft >= 0) {
                const int nd = (int)g.tok.size() - 1;
                pump.n_draft += nd;
                pump.n_accept += g.acc - 1;
                pump.all_draft += nd;
                pump.all_accept += g.acc - 1;
                if (g.cbin >= 0) {   // copied
                    pump.all_copy += nd;
                    pump.all_copy_acc += g.acc - 1;
                }
                if (!dense && g.acc <= nd)   // the state after its last kept token
                    g.sq->sbuf = (g.sq->sbuf + g.acc) % sbuf_count(g.sq->slot, n2, std::min(n2, qfn::mtp_chain), nbuf);
            }

            if (dense)   // the drafts that stood, in its log
                g.sq->sbuf = g.draft >= 0 ? g.acc - 1 : 0;

            // calibration, from the kept rows' samples: a draft reached (every one before it equal to its row's sample)
            // stands where it equals its own row's sample, so the drafter's first draft and the copied drafts found count
            // whether verified or not
            const qfn::Seq* q = g.sq;
            if (g.sample && !g.prompt && (q->own >= 0 || !q->found.empty())) {
                const vector<int> o = kept(g);
                if (q->own >= 0 && o[0] >= 0)
                    macc = 0.99 * macc + 0.01 * (o[0] == q->own);
                for (size_t k = 0; k < std::min(q->found.size(), o.size()) && o[k] >= 0; k++) {
                    ccal.add(q->fbin, (int)k, q->found[k] == o[k]);
                    if (q->found[k] != o[k])
                        break;
                }
            }
        }

        if (fl[w].sig)
            fl[w].sig->signal(A::DONE);
        fl[w].sig.reset();
        return w;
    };

    // one wave at a time in stage 0: the next starts when the last one has moved on, so the waves pipeline
    auto stage0_busy = [&] {
        for (auto& f : fl)
            if (ndev > 1 && f.s && !f.s->past0)
                return true;
        return false;
    };

    // every wave is in use: their number is what keeps the hardware busy (`waves`), the running streams are spread
    // evenly over them
    auto least = [&](const vector<qfn::Seq*>& act) {   // the wave with the fewest sequences
        vector<int> n(waves, 0);
        for (qfn::Seq* q : act)
            n[q->wave]++;
        return (int)(std::min_element(n.begin(), n.end()) - n.begin());
    };

    // the KV page pool: the free pages; a sequence's pages, taken and given back. A free page that still holds a run of
    // tokens keeps its page key (rt/kvstore.h): a copy into VRAM of a stream that starts with those tokens takes the page
    // back instead of copying it, and other uses take such pages only when no other page is free, the longest free first
    // (a sequence's last pages before its first ones, which more prompts share)
    vector<int> free_pages;                                     // free pages holding nothing reusable
    std::list<int> cold;                                        // free pages with a key, the longest free first
    unordered_map<kvs::Key, std::list<int>::iterator, kvs::KeyHash> cached;   // page key -> its page in cold
    vector<kvs::Key> pkey;                                                     // per page in cold: its key
    auto reset_pages = [&] {
        free_pages.clear();
        for (int i = kv_pages() - 1; i >= 0; i--)
            free_pages.push_back(i);
        cold.clear();
        cached.clear();
        pkey.assign(kv_pages(), kvs::Key{});
    };

    reset_pages();
    auto nfree = [&] { return (int)(free_pages.size() + cold.size()); };
    auto take_page = [&] {
        int p;
        if (!free_pages.empty()) {
            p = free_pages.back();
            free_pages.pop_back();
        } else {
            p = cold.front();
            cold.pop_front();
            cached.erase(pkey[p]);
        }

        return p;
    };

    auto take_pages = [&](qfn::Seq* q, int n) {
        for (int i = 0; i < n; i++)
            q->pages.push_back(take_page());
    };

    auto claim = [&](kvs::Key k) {   // the free page holding key k, taken (-1: none)
        auto it = cached.find(k);
        if (it == cached.end())
            return -1;

        const int p = *it->second;
        cold.erase(it->second);
        cached.erase(it);
        return p;
    };

    // the pages of the first tok.size() of tok (keyed) still holding their tokens, taken; a page for each other
    auto claim_pages = [&](qfn::Seq* q, const vector<int>& tok, bool mtp, vector<kvs::Key>& pk, vector<char>& have) {
        pk = kv.page_keys(tok, (int)tok.size(), mtp);
        for (const kvs::Key& k : pk) {
            q->pages.push_back(claim(k));
            have.push_back(q->pages.back() >= 0);
        }

        for (int& p : q->pages)
            if (p < 0)
                p = take_page();
    };

    // pages given back; with tok (the tokens they held, keyed), each page holding some of them keeps its key
    auto give_pages = [&](const vector<int>& pages, const vector<int>& tok = {}, bool mtp = true) {
        const vector<kvs::Key> pk = kv.pin && !tok.empty() ? kv.page_keys(tok, (int)tok.size(), mtp) : vector<kvs::Key>();
        vector<int> kept;
        for (size_t k = pages.size(); k-- > 0;) {
            auto it = k < pk.size() ? cached.find(pk[k]) : cached.end();
            if (k >= pk.size() || it != cached.end()) {   // another free page with these tokens stays, as recent
                if (it != cached.end())
                    cold.splice(cold.end(), cold, it->second);
                free_pages.push_back(pages[k]);
                continue;
            }

            cold.push_back(pages[k]);
            cached[pk[k]] = std::prev(cold.end());
            pkey[pages[k]] = pk[k];
            kept.push_back(pages[k]);
        }

        if (nfree() == kv_pages())   // every page free: the empty ones from page 0 again (a tidy page table)
            std::sort(free_pages.rbegin(), free_pages.rend());
        if (!kept.empty())   // for the UI: pages that keep their tokens
            pump.note(F_SEQ, "{\"ev\":\"cache\",\"pages\":" + page_list(kept) + "}");
    };

    // ---- test: the goldens' argmax agreement
    if (mode == "test") {
        struct Case : qfn::Seq {
            int cs;            // its number
            int np, ng;        // prompt tokens, golden tokens checked
            int a = 0;         // argmax agreements
            int first = -1;    // the first miss
            float gap = 0;     // its logit gap
            vector<int> ids;   // the prompt, then the golden tokens
            uint64_t t0 = 0;
        };

        deque<unique_ptr<Case>> todo;
        for (const Golden& g : read_goldens(golden)) {
            auto c = make_unique<Case>();
            c->nv = A::NV;
            c->np = g.np;
            c->ng = std::min(g.ng, LMAX);
            c->ids = g.ids;
            c->cs = (int)todo.size();
            todo.push_back(std::move(c));
        }

        int total = 0, agree = 0;
        auto check = [&](Case& c, const float* lo, int i) {   // golden token i against the argmax of its logits
            const int am = (int)(std::max_element(lo, lo + A::NV) - lo);
            if (am == c.ids[c.np + i]) {
                c.a++;
            } else if (c.first < 0) {
                c.first = i;
                c.gap = lo[am] - lo[c.ids[c.np + i]];
            }
        };

        auto report = [&](Case& c) {
            printf("case %d: %d prompt + %d gen tokens, argmax agrees %d/%d, first miss %d (gap %.3f) (%.2f s)\n", c.cs, c.np, c.ng, c.a,
                   c.ng, c.first, c.gap, (now_ns() - c.t0) / 1e9);
            total += c.ng;
            agree += c.a;
        };

        const uint64_t t_all = now_ns();
        if (!incr && batch <= 1) {
            // teacher-forced: the whole case in one step, logits for the last ng rows
            for (auto& c : todo) {
                if (c->np + c->ng - 1 > TMAX) {
                    printf("case %d: too long for one step, skipped\n", c->cs);
                    continue;
                }

                c->t0 = now_ns();
                take_pages(c.get(), (c->np + c->ng + KP - 1) / KP);
                auto segs = make_shared<vector<qfn::Seg>>();
                segs->push_back(
                    { c.get(), vector<int>(c->ids.begin(), c->ids.begin() + c->np + c->ng - 1), c->ng, 0, -1, false, true, true });
                launch(0, segs);
                for (Step* s = nullptr; !s;)
                    for (Step* d : pump.wait(2))
                        s = d;
                finish(fl[0].s);
                for (int i = 0; i < c->ng; i++)
                    check(*c, logits_of(0) + (size_t)i * A::NV, i);
                report(*c);
                give_pages(c->pages);
            }
        } else {
            // prefill, then one decode step per golden token (teacher forcing), up to `batch` cases at once
            vector<Case*> act;
            vector<int> free_slots;
            for (int i = slots - 1; i >= 0; i--)
                free_slots.push_back(i);
            auto seqs = [&] {
                vector<qfn::Seq*> v;
                for (Case* c : act)
                    v.push_back(c);
                return v;
            };

            size_t next_case = 0;
            for (;;) {
                while (next_case < todo.size() && (int)act.size() < std::max(batch, 1) && !free_slots.empty() &&
                       (int)free_pages.size() * KP >= todo[next_case]->np + todo[next_case]->ng) {
                    Case* c = todo[next_case++].get();
                    c->slot = free_slots.back();
                    free_slots.pop_back();
                    take_pages(c, (c->np + c->ng + KP - 1) / KP);
                    c->wave = least(seqs());
                    c->pending.assign(c->ids.begin(), c->ids.begin() + c->np);
                    c->t0 = now_ns();
                    c->id = (uint32_t)c->cs;
                    seq_note("admit", c, c->np, c->ng);
                    act.push_back(c);
                }

                if (act.empty())
                    break;

                for (int w = 0; w < waves; w++) {
                    if (fl[w].s || stage0_busy())
                        continue;

                    auto segs = build(w, seqs(), false);
                    if (!segs->empty())
                        launch(w, segs);
                }

                for (Step* s : pump.wait(2)) {
                    const int w = finish(s);
                    for (auto& g : *fl[w].segs) {
                        if (!g.nlog)
                            continue;

                        Case* c = static_cast<Case*>(g.sq);
                        check(*c, logits_of(w) + (size_t)(g.lrow0 + g.nlog - 1) * A::NV, c->gen);
                        c->next = c->ids[c->np + c->gen];
                        if (++c->gen == c->ng) {
                            report(*c);
                            seq_note("done", c, c->gen, 2);
                            free_slots.push_back(c->slot);
                            give_pages(c->pages);
                            act.erase(std::find(act.begin(), act.end(), c));
                        }
                    }

                    fl[w].segs.reset();
                }
            }
        }

        printf("total agreement %d/%d = %.1f%% in %.2f s\n", agree, total, 100.0 * agree / std::max(1, total), (now_ns() - t_all) / 1e9);
        for (int i = 0; i < 20; i++)   // let the telemetry drain (the routing counts are not saved: a test changes no residency)
            pump.wait(10);
        fflush(stdout);
        if (pump.trace)
            fclose(pump.trace);
        std::_Exit(0);   // lane threads are never joined: returning would std::terminate (and dump core on Linux)
    }

    // ---- serve: up to `slots` sequences, each homed on a wave; a wave's step batches its decode tokens and prompt chunks
    vector<unique_ptr<qfn::Seq>> act;   // the sequences with a slot
    vector<int> free_slots;
    for (int i = slots - 1; i >= 0; i--)
        free_slots.push_back(i);
    auto seqs = [&] {
        vector<qfn::Seq*> v;
        for (auto& q : act)
            v.push_back(q.get());
        return v;
    };

    auto take_slot = [&] {   // the lowest free slot: the ones that may draft (MTP) come first
        auto it = std::min_element(free_slots.begin(), free_slots.end());
        const int s = *it;
        free_slots.erase(it);
        return s;
    };

    // sequences waiting for a slot and KV pages, first come first served: new requests, streams parked at a page
    // boundary (their state in host memory), and after a reconfiguration the ones beyond the new slots or pages
    deque<unique_ptr<qfn::Seq>> waitq;
    map<Step*, shared_ptr<vis::Task>> vsteps;   // images being encoded: their steps
    deque<shared_ptr<vis::Task>> vqueue;        // RAM -> GPU streaming images waiting for idle wave scratch
    auto encode = [&](qfn::Seq* q) {            // a GPU job on the encoder's GPU for each image q still has to run
        for (auto& im : q->imgs) {
            if (im.sent || im.p0 + im.nx * im.ny <= (int)q->toks.size())
                continue;

            im.sent = true;
            auto t = im.task;
            if (vis_stream) {
                vqueue.push_back(t);
                continue;
            }
            Step* s = new Step;
            s->id = next_id++;
            s->wave = -1;
            s->t0 = now_ns();
            if (vis_cpu) {
                Job* j = add_job(s, &io, K_VISION, -1);
                j->cpu = [&venc, t](Job&, int) { venc.encode(*t, nullptr); };
            } else {
                Job* j = add_job(s, gpu[venc.dev], K_VISION, -1);
                j->gpu = [&venc, t](Job&, void* st) { venc.encode(*t, (cudaStream_t)st); };
            }
            vsteps[s] = t;
            submit(s);
        }
    };

    // the pages a sequence takes when it joins: its tokens to run, and a page more (the context at most)
    auto need = [](const qfn::Seq* q) {
        return std::min((context_tokens + KP - 1) / KP, (int)(q->toks.size() + q->pending.size() + KP - 1) / KP + 1);
    };

    // bench: requests made here instead of by the front end
    const bool bench = mode == "bench";

    struct BenchSeq {
        uint64_t t0 = 0, first = 0, end = 0, last = 0;   // requested, its first token, done, its latest token
        uint64_t hash = 1469598103934665603ull;   // FNV-1a of the output
        int n = 0, prompt = 0;                    // tokens generated, prompt tokens
    };

    vector<BenchSeq> bs;    // per request id: the warm-up's, then the measured pass's
    double bench_cpu = 0;   // process CPU seconds at the start of the measured phase
    uint64_t bench_naps = 0;
    int bench_done = 0;   // sequences done in this phase
    int phase = 0;        // 0: a warm-up pass of 16 tokens each, 1: measured
    vector<vector<int>> prompts;
    vector<int> late;          // --late: its prompt, request id 2 * streams
    uint64_t t_meas = 0;       // the measured pass began
    uint64_t late_n[3] = {};   // the measured streams' tokens by: the before window's start, the late request, its first token
    uint64_t late_t[3] = {};
    int late_busy = 0;              // measured streams still decoding at its first token
    vector<double> late_gap[2];     // inter-token gaps of the measured streams (ms): before, during its prefill
    auto enqueue = [&](int tokens) {   // a request per stream, `tokens` each
        lock_guard l(rq_mu);
        for (int i = 0; i < streams; i++) {
            const int id = phase * streams + i;
            rq.push_back(Request{ (uint32_t)id, (uint32_t)tokens, 0, (uint32_t)id, 0.0f, 1.0f, {}, prompts[i] });
            rq.back().sampling = bench_smp;
            bs[id].t0 = now_ns();
            bs[id].prompt = (int)prompts[i].size();
        }
    };

    if (bench) {   // golden prompts (or runs of golden tokens of --prompt-len), greedy, `tokens` each
        vector<vector<int>> cases;
        for (const Golden& g : read_goldens(golden))
            cases.push_back(prompt_len > 0 ? g.ids : vector<int>(g.ids.begin(), g.ids.begin() + g.np));
        vector<int> all;
        for (auto& c : cases)
            all.insert(all.end(), c.begin(), c.end());
        bs.resize(2 * streams + 1);
        vector<vector<int>> given;   // --prompts: e.g. tool/load.py --dump, so bench and load.py run the same work
        std::ifstream pf(prompts_path);
        for (string line; std::getline(pf, line);) {
            std::istringstream ss(line);
            vector<int> t;
            for (int v; ss >> v;)
                t.push_back(v);
            if (!t.empty())
                given.push_back(t);
        }

        if (!prompts_path.empty() && given.empty()) {
            fprintf(stderr, "no prompts in %s\n", prompts_path.c_str());
            std::_Exit(1);
        }

        for (int i = 0; i < streams; i++) {
            vector<int> t;
            if (!given.empty()) {
                t = given[i % given.size()];
            } else if (prompt_len > 0) {
                for (int k = 0; k < prompt_len; k++)
                    t.push_back(all[(i * 97 + k) % all.size()]);
            } else {
                t = cases[i % cases.size()];
            }

            prompts.push_back(t);
        }

        if (!late_path.empty()) {
            std::ifstream lf(late_path);
            string line;
            std::getline(lf, line);
            std::istringstream ss(line);
            for (int v; ss >> v;)
                late.push_back(v);
        }

        printf("bench: %d streams, %d tokens each, after a warm-up pass of 16\n", streams, bench_tokens);
        enqueue(16);
    }

    // a token (tok >= 0) and / or the end of a stream (reason as in F_TOKENS) to the front end, or to the bench
    auto reply = [&](uint32_t id, bool done, uint32_t reason, int tok, uint64_t client) {
        pump.n_gen += tok >= 0;
        uint32_t m[5] = { id, done ? 1u : 0u, reason, tok >= 0 ? 1u : 0u, (uint32_t)tok };
        net.send(F_TOKENS, m, tok >= 0 ? 20 : 16, client);
        if (!bench || id >= bs.size())
            return;

        BenchSeq& b = bs[id];
        const uint64_t t = now_ns();
        const bool meas = phase == 1 && id >= (uint32_t)streams && id < 2u * streams;
        if (tok >= 0) {
            if (!b.first)
                b.first = t;
            if (meas && b.last && late_t[0]) {   // its gap, in the window before the late prompt or during its prefill
                if (!late_t[1])
                    late_gap[0].push_back((t - b.last) / 1e6);
                else if (!late_t[2])
                    late_gap[1].push_back((t - b.last) / 1e6);
            }

            b.last = t;
            b.n++;
            for (int k = 0; k < 3; k++)
                late_n[k] += meas && !late_t[k];
            b.hash = (b.hash ^ (uint32_t)tok) * 1099511628211ull;
            if (id == 2u * streams && !late_t[2]) {
                late_t[2] = t;
                for (int i = streams; i < 2 * streams; i++)
                    late_busy += bs[i].first && !bs[i].end;
            }
        }

        if (done) {
            b.end = t;
            bench_done += id < 2u * streams;
        }
    };

    // a sequence done (reason as in F_TOKENS: 1 stop, 2 length, 3 cancelled, 4 context full): its slot and pages come
    // back, after its snapshot is copied out
    auto drop = [&](qfn::Seq* q, int reason) {
        seq_note("done", q, q->gen, reason);
        if (reason < 4 && kv_worth(q)) {
            held.push_back(kv.save(q->slot, q->sbuf, q->pages, q->keyed(q->toks), q->mtp_ok));   // the end of the stream
            kv_note(*held.back(), 0);
        } else {
            free_slots.push_back(q->slot);
            give_pages(q->pages, q->keyed(q->toks), q->mtp_ok);
        }

        q->pages.clear();
        pages_note(q);
        act.erase(std::find_if(act.begin(), act.end(), [&](auto& p) { return p.get() == q; }));
    };

    // settings from the front end
    uint64_t t_save = now_ns(), t_sweep = t_save;   // the last stats save and KV sweep
    uint64_t t_graph_mem = t_save;
    bool reconf_pending = false;   // a drain-class setting changed: likewise, then rebuild the memory
    bool edits_pending = false;    // abliterated changed: likewise, then switch the edits
    auto apply = [&](const string& js) {
        bool changed = false;
        for (auto& [k, v] : parse_flat_json(js)) {
            if (k == "dream_pin")   // not a setting: a request's id, 0 for none
                dream_pin = (uint32_t)atoi(v.c_str());
            Setting* p = cfg.find(k);
            if (!p)
                continue;

            const string old = p->val;
            if (!cfg.set(k, v, "ui") || p->val == old)
                continue;

            changed = true;
            printf("setting %s: %s -> %s (%s)\n", p->key.c_str(), old.c_str(), p->val.c_str(), p->cls.c_str());
            if (p->cls == "live") {
                prefill_budget = cfg.i("prefill_budget");
                for (auto& p : pipes)
                    p.residual = cfg.choice("residual_format");
                for (auto& p : dpipes)
                    p.residual = cfg.choice("residual_format");
                stage0_waves = cfg.i("stage0_waves");
                prefill_workers = cfg.i("prefill_workers");
                prefill_kernels = cfg.i("prefill_kernels");
                lanes();
                kv_sizes();
                edits_pending = has_edits && cfg.b("abliterated") != abliterated;
                if (kv.on && (p->key == "kv_disk_days" || p->key == "kv_disk_gib"))
                    kv.sweep_later();
            } else if (p->cls == "drain" && !dense) {   // (a dense model has no live memory rebuild yet)
                reconf_pending = true;
            }
        }

        if (changed) {
            cfg.pending(dense);
            cfg.save();
        }
        cfg.applied++;
        publish(false);
    };

    // drain-class settings, with nothing in flight: the sequence state and the expert cache are reallocated for the
    // new slots / KV format / VRAM budget, every graph is rebuilt, and the running sequences are prefilled again
    // from their tokens (their state lived in the old buffers), so they continue where they were
    auto reconfigure = [&] {
        const uint64_t t0 = now_ns();
        for (auto& m : stages)
            m->clear_graphs();
        for (auto& gm : graph_memory)
            gm.reset();
        mem_settings();
        kvt = kv_format();
        sfmt = cfg.choice("state_format");
        graph_max = cfg.i("graphs");
        set_chain();
        size_state(false, {});

        // the sequences, running and waiting: everything they ran becomes pending again (a parked one's saved state
        // too); in order, the running ones take the new slots and pages while those last, the rest wait at the head of
        // the queue
        auto again = [&](qfn::Seq* q) {
            vector<int> all = q->toks;
            if (q->next >= 0)
                all.push_back(q->next);   // sampled and sent, not run yet
            all.insert(all.end(), q->pending.begin(), q->pending.end());
            q->pending = std::move(all);
            q->toks.clear();
            q->next = -1;
            q->fresh = true;
            q->draft = -1;
            q->more.clear();
            q->sbuf = 0;
            q->mtp_ok = true;
            q->blob.reset();
            q->pages.clear();
        };

        free_slots.clear();
        reset_pages();   // the state is reallocated: no page holds anything
        deque<unique_ptr<qfn::Seq>> over;   // running ones beyond the new slots or pages
        int ns = 0;
        for (auto it = act.begin(); it != act.end();) {
            qfn::Seq* q = it->get();
            again(q);
            if (ns < slots && nfree() >= need(q)) {
                q->slot = ns++;
                take_pages(q, need(q));
                seq_note("reset", q, (int)q->pending.size(), q->max_new);
                pages_note(q);
                ++it;
            } else {
                seq_note("park", q, q->gen, 0);
                q->slot = -1;
                over.push_back(std::move(*it));
                it = act.erase(it);
            }
        }

        for (auto& q : waitq)
            again(q.get());
        waitq.insert(waitq.begin(), std::make_move_iterator(over.begin()), std::make_move_iterator(over.end()));
        for (int i = slots - 1; i >= ns; i--)
            free_slots.push_back(i);

        // the state and the expert cache, reallocated
        for (Space* x : ss)
            x->release();
        for (Space* x : xs)
            x->release();
        cap = caps();
        for (int attempt = 0;; attempt++) {
            for (auto& flag : xc.on_gpu)
                flag = false;
            for (auto& y : xc.L) {
                std::fill(y.slot.begin(), y.slot.end(), -1);
                y.ex.clear();
                y.slab = nullptr;
                y.dslot = nullptr;
                y.spares.clear();
            }

            xc.fill(gpu_of(), cap, true);
            spark_fill();
            bool ok = true;
            for (int d = 0; d < ndev; d++) {
                if (!ss[d]->base && !ss[d]->reserve(state_bytes(d))) {
                    fprintf(stderr, "reconfigure: no VRAM for the state of %d slots on GPU%d\n", slots, gpu_no(d));
                    std::_Exit(1);
                }

                if (!xs[d]->reserve(xc.bytes_on(d) + (size_t)A::NL * 4096 + (spark ? dxc.bytes_on(d) + dsf::SNB * 4096 : 0))) {
                    ok = false;
                    cap[d] = cap[d] > (1ull << 30) ? cap[d] - (1ull << 30) : 0;
                }
            }

            if (ok)
                break;

            for (Space* x : xs)   // something else took VRAM since the start: 1 GiB less and again
                x->release();
            if (attempt == 8) {
                fprintf(stderr, "reconfigure: no VRAM for the expert cache\n");
                std::_Exit(1);
            }
        }

        xc.place(xs);
        if (spark)
            dxc.place(xs);
        if (!loading->reserve(ndev * TensorCache::K * ring_ch)) {
            fprintf(stderr, "cannot reserve model load staging\n");
            std::_Exit(1);
        }

        for (int d = 0; d < ndev; d++)
            ring.push_back(loading->alloc(TensorCache::K * ring_ch, "load staging ring", 4096));
        for (int k = 0; k < 1 + spark; k++) {   // the model's resident experts, then DSpark's
            Step* up = k ? dxc.plan_load(&io, gpu, ring, next_id++, ring_ch) : xc.plan_load(&io, gpu, ring, next_id++, ring_ch);
            if (!up->jobs.empty()) {
                submit(up);
                pump.wait_for(up);
                pump.account(up);
            }

            delete up;
        }
        loading->release();
        ring.clear();

        // the stages over the new state
        for (auto& m : stages) {
            if constexpr (A::qfn)
                m->cache_buffers();
            m->graph_max = graph_max;
            m->nslot = slots;
            m->npage = kv_pages();
            m->kvt = kvt;
            m->sfmt = sfmt;
            m->n2 = n2;
        }

        for (int d = 0; d < ndev; d++) {
            pipes[0].stages[d]->state_buffers(A::Model::space_dv(ss[d]));
            for (int w = 1; w < waves; w++)
                pipes[w].stages[d]->share_state(*pipes[0].stages[d]);
        }

        prepare_graphs();
        pump.slots = slots;
        string resident;
        for (int d = 0; d < ndev; d++)
            resident += (d ? ", " : "") + gpu_name(d) + " " + to_string(xc.bytes_on(d) >> 20) + " MiB";
        printf("reconfigured in %.2f s: %d slots, KV %s, %d experts resident (%s), %zu sequences prefilled again\n", (now_ns() - t0) / 1e9,
               slots, kv_name(kvt).c_str(), xc.resident(), resident.c_str(), act.size());
        publish(true);
        for (auto& q : act)   // the UI's page table starts over with the hello
            pages_note(q.get());
    };

    // abliterated switched, with nothing in flight: the graphs are recorded again, and the running sequences go on from
    // where they are, what they leave in the snapshots theirs alone
    auto switch_edits = [&] {
        const uint64_t t0 = now_ns();
        for (auto& m : stages)
            m->clear_graphs();
        for (auto& m : dstages)
            m->clear_graphs();
        for (auto& gm : graph_memory)
            gm.reset();
        abliterated = !abliterated;
        prepare_graphs();
        const auto ran = [&](auto& q) { q->mix = q->toks.empty() ? abliterated : (uint32_t)(now_ns() ^ q->id) | 2; };
        std::for_each(act.begin(), act.end(), ran);
        std::for_each(waitq.begin(), waitq.end(), ran);
        printf("abliteration %s in %.2f s, %zu sequences running\n", abliterated ? "on" : "off", (now_ns() - t0) / 1e9, act.size());
    };

#ifndef _WIN32
    fb::Sampler prof;
#endif

    // ---- the conductor's loop
    pump.phase.clear();
    for (;;) {
        if (auto value = inspector.take(); !value.empty())
            net.send(F_TENSOR, value.data(), value.size());
        if (heap_req.exchange(false)) {
            auto js = heap::snapshot();
            js.pop_back();
            js += ",\"caches\":{\"expert_hits\":" + to_string(xc.dram_hits()) + ",\"expert_misses\":" + to_string(xc.dram_misses()) +
                  ",\"expert_bytes\":" + to_string(xc.dram_bytes()) + ",\"ngram_hits\":" + to_string(tc.ngram.hits.load()) +
                  ",\"ngram_misses\":" + to_string(tc.ngram.misses.load()) + ",\"upload_bytes\":" + to_string(xc.uploaded.load()) +
                  ",\"demote_bytes\":" + to_string(xc.demoted.load()) + "}}";
            net.send(F_HEAP, js.data(), js.size());
        }

        // housekeeping
        if (now_ns() - t_save > 30000000000ull) {   // routing counts
            xc.save();
            dxc.save();
            t_save = now_ns();
        }

        if (kv.on && now_ns() - t_sweep > 3600000000000ull) {   // KV snapshots past their days
            kv.sweep_later();
            t_sweep = now_ns();
        }

        if (now_ns() - t_graph_mem > 1000000000ull) {
            t_graph_mem = now_ns();
            bool changed = false;
            for (auto& gm : graph_memory)
                changed |= gm.changed.exchange(false);
            if (changed)
                pump.note(F_MEM, spaces.json());
        }

        // bench: the warm-up done, the measured pass; that done, the summary
        if (bench && bench_done == streams && phase == 0) {
            printf("bench: warm-up done in %.2f s\n", (now_ns() - bs[0].t0) / 1e9);
            phase = 1;
            bench_done = 0;
#ifndef _WIN32
            if (getenv("FB_PROF"))
                prof.start(1000, true);
#endif
            bench_cpu = cpu_seconds();
            for (GpuLane* g : gpu)
                bench_naps -= g->naps;
            nvtxRangePushA("bench measured");
            enqueue(bench_tokens);
            t_meas = now_ns();
        }

        // --late: the before window from half its arrival time, then the prompt
        if (bench && phase == 1 && !late.empty() && !late_t[1]) {
            const double el = (now_ns() - t_meas) / 1e9;
            if (!late_t[0] && el >= late_at / 2)
                late_t[0] = now_ns();
            if (el >= late_at) {
                lock_guard l(rq_mu);
                const uint32_t id = 2 * streams;
                rq.push_back(Request{ id, 8, 0, id, 0.0f, 1.0f, {}, late });
                bs[id].t0 = late_t[1] = now_ns();
                bs[id].prompt = (int)late.size();
            }
        }

        if (bench && bench_done == streams && (late.empty() || bs[2 * streams].end)) {
            nvtxRangePop();
            uint64_t t0 = UINT64_MAX, t1 = 0, gen = 0, hash = 0;
            double ttft = 0, ttft_max = 0, rate = 0;
            for (int i = streams; i < 2 * streams; i++) {
                const BenchSeq& b = bs[i];
                t0 = std::min(t0, b.t0);
                t1 = std::max(t1, b.end);
                gen += b.n;
                hash = hash * 31 + b.hash;
                const double f = (b.first - b.t0) / 1e9;
                ttft += f;
                ttft_max = std::max(ttft_max, f);
                if (b.n > 1)
                    rate += (b.n - 1) / ((b.end - b.first) / 1e9);
            }

            const double wall = (t1 - t0) / 1e9;
            printf("bench: %d streams, %llu tokens in %.2f s = %.1f tok/s aggregate; first token %.2f s mean, %.2f s max; "
                   "%.1f tok/s per stream while decoding\n",
                   streams, (unsigned long long)gen, wall, gen / wall, ttft / streams, ttft_max, rate / streams);
            for (GpuLane* g : gpu)
                bench_naps += g->naps;
            printf("bench: output hash %016llx\n", (unsigned long long)hash);
            if (!late.empty()) {
                auto rate = [&](int a) { return (late_n[a + 1] - late_n[a]) / ((late_t[a + 1] - late_t[a]) / 1e9); };
                auto pc = [](vector<double>& v, double p) {
                    std::sort(v.begin(), v.end());
                    return v.empty() ? 0.0 : v[std::min(v.size() - 1, (size_t)(p * v.size()))];
                };
                const double pf = (late_t[2] - late_t[1]) / 1e9;
                printf("bench: late prompt of %zu tokens at %.1f s: first token after %.2f s (%.0f tok/s), %d of %d streams "
                       "decoding then\n",
                       late.size(), late_at, pf, late.size() / pf, late_busy, streams);
                for (int a = 0; a < 2; a++)
                    printf("bench:   %s: %.1f tok/s aggregate, token gaps p50 %.0f ms, p90 %.0f, p99 %.0f, max %.0f\n",
                           a ? "during its prefill" : "before it         ", rate(a), pc(late_gap[a], 0.5), pc(late_gap[a], 0.9),
                           pc(late_gap[a], 0.99), pc(late_gap[a], 1.0));
            }
            if (pump.all_draft) {
                printf("bench: MTP drafts %llu, accepted %.1f%% (warm-up included)\n", (unsigned long long)pump.all_draft,
                       100.0 * pump.all_accept / pump.all_draft);
            }
            if (pump.all_copy)
                printf("bench: of them copied %llu, accepted %.1f%%\n", (unsigned long long)pump.all_copy,
                       100.0 * pump.all_copy_acc / pump.all_copy);
            printf("bench: decode steps %.1f ms + %.2f ms a row (the planner's fit)\n", vcost.a(), vcost.b());
            if (n_park)
                printf("bench: %llu parks (warm-up included), their unparks took back %llu of %llu pages still in VRAM\n",
                       (unsigned long long)n_park, (unsigned long long)n_kept, (unsigned long long)n_back);

            auto pct = [](uint64_t h, uint64_t m) { return h + m ? 100.0 * h / (h + m) : 0.0; };
            if (!dense) {
                printf("bench: DRAM caches (warm-up included): experts %.1f%% of %llu, n-gram rows %.1f%% of %llu\n",
                       pct(xc.dram_hits(), xc.dram_misses()), (unsigned long long)(xc.dram_hits() + xc.dram_misses()),
                       pct(tc.ngram.hits, tc.ngram.misses), (unsigned long long)(tc.ngram.hits + tc.ngram.misses));
                if (xc.upload)
                    printf("bench: expert transfers (warm-up included): %.3f GiB staged, %.3f GiB demoted; %.3f GiB in DRAM, %zu duplicate "
                           "bytes\n",
                           xc.uploaded.load() / 1073741824.0, xc.demoted.load() / 1073741824.0, xc.dram_bytes() / 1073741824.0,
                           xc.duplicate_bytes());
            }

            while (pstep)   // the promotions in flight, then the device residency against the host's
                for (Step* s : pump.wait(2))
                    if (s == pstep) {
                        pump.account(s);
                        delete s;
                        pstep = nullptr;
                    }
            if (!dense)
                printf("bench: %llu expert promotions (%llu read from the files), residency check %s\n",
                       (unsigned long long)xc.n_promo.load(), (unsigned long long)xc.n_promo_read.load(), xc.verify_all() ? "FAILED" : "ok");
            printf("bench: process CPU %.2f cores (all threads), GPU lane naps %.0f/s (poll spin %d us, max %d us)\n",
                   (cpu_seconds() - bench_cpu) / wall, bench_naps / wall, cfg.i("poll_spin_us"), cfg.i("poll_max_us"));
            for (int d = 0; d < ndev; d++) {
                auto& gm = graph_memory[d];
                printf("bench: GPU%d graphs %zu, observed graph/driver growth %.1f MiB, direct fallbacks %zu\n", gpu_no(d), gm.captured,
                       gm.space->used / 1048576.0, gm.bypassed);
                size_t free, total;
                CK(cudaSetDevice(d));
                CK(cudaMemGetInfo(&free, &total));
                printf("bench: GPU%d events %zu, device memory change since preparation %+.1f MiB\n", gpu_no(d), gpu[d]->event_count.load(),
                       ((double)gm.free_at_init - free) / 1048576.0);
            }

            for (int i = 0; i < 40; i++)   // let the telemetry drain into the trace
                pump.wait(5);
            if (pump.trace)
                fclose(pump.trace);
#ifndef _WIN32
            if (getenv("FB_PROF")) {
                prof.finish();
                fb::report(prof, getenv("FB_PROF"), 0);
                printf("bench: profile of %llu samples -> %s\n", (unsigned long long)prof.total, getenv("FB_PROF"));
            }
#endif
            if (!dense) {
                xc.save();
                dxc.save();
            }
            fflush(stdout);
            std::_Exit(0);
        }

        // settings from the front end
        vector<string> sets_now;
        {
            lock_guard l(rq_mu);
            sets_now.swap(sets);
        }

        for (auto& js : sets_now)
            apply(js);

        // the requests join the queue; cancels; copies done (a parked stream to the back of the queue); then the queue's
        // head joins while there is a slot and the pages it needs (first come first served: no one passes the head)
        {
            lock_guard l(rq_mu);
            while (!rq.empty()) {
                Request r = std::move(rq.front());
                rq.pop_front();
                if (r.client && r.client != net.client)
                    continue;

                if (r.tok.size() + 1 > (size_t)qfn::CTX) {
                    reply(r.id, true, 4, -1, r.client);
                    continue;
                }

                auto q = make_unique<qfn::Seq>();
                q->mix = abliterated;
                q->nv = A::NV;
                q->id = r.id;
                q->client = r.client;
                q->pending = r.tok;
                q->stop = r.stop;
                q->max_new = (int)r.max_new;
                q->smp = r.sampling;
                q->bias = std::move(r.bias);
                q->rng.seed(r.seed);
                q->keep = r.keep;
                q->cache_ends = q->keep.empty() || q->keep.back() == (int)r.tok.size();
                q->min_new = r.min_new;
                q->think = r.think;
                q->think_end = r.think_end;
                q->close.assign(r.close.rbegin(), r.close.rend());
                q->partial = r.partial;
                bool bad = false;   // images: vision on, their pads in the prompt, their size
                for (auto& im : r.imgs) {
                    const int n = im.nx * im.ny;
                    bad |= !vis_on || !venc.valid(im.nx, im.ny, im.w, im.h) || im.p0 < 0 || im.p0 + n > (int)r.tok.size();
                    for (int k = 0; !bad && k < n; k++)
                        bad |= r.tok[im.p0 + k] != info->image_pad;
                }

                if (bad) {
                    printf("request %u: bad images, refused\n", r.id);
                    reply(r.id, true, 4, -1, r.client);
                    continue;
                }

                for (auto& im : r.imgs) {   // encoded once admitted (encode), unless a snapshot covers them
                    auto t = make_shared<vis::Task>();
                    t->rgb = std::move(im.rgb);
                    t->h = im.h;
                    t->w = im.w;
                    q->imgs.push_back({ im.p0, im.nx, im.ny, t, im.hash });
                }

                waitq.push_back(std::move(q));
            }

            for (auto& q : act)
                if ((q->client && q->client != net.client) ||
                    std::find(cancels.begin(), cancels.end(), pair(q->client, q->id)) != cancels.end())
                    q->cancel = true;
            for (auto it = waitq.begin(); it != waitq.end();) {   // cancelled while waiting
                qfn::Seq* q = it->get();
                if (!q->cancel && (!q->client || q->client == net.client) &&
                    std::find(cancels.begin(), cancels.end(), pair(q->client, q->id)) == cancels.end()) {
                    ++it;
                    continue;
                }

                reply(q->id, true, 3, -1, q->client);
                if (q->admitted)
                    seq_note("done", q, q->gen, 3);
                it = waitq.erase(it);
            }

            if (imager) {
                for (auto& t : image_rq)
                    imager->add(std::move(t));
                image_rq.clear();
                for (auto& [client, id] : cancels)
                    imager->cancel(client, id);
                for (string& list : lora_rq)
                    imager->loras(std::move(list));
                lora_rq.clear();
            }
            cancels.clear();
        }

        for (auto it = act.begin(); it != act.end();) {   // copies done; a restore that failed runs the whole prompt after all
            qfn::Seq* q = it->get();
            if (!q->kv || !q->kv->state) {
                ++it;
                continue;
            }

            kv_note(*q->kv, q->kv->state);
            if (q->kv->park && q->kv->save) {   // parked: its slot and pages come back, it waits at the back of the queue
                n_park++;
                q->blob = q->kv->blob;
                q->kv.reset();
                seq_note("park", q, q->gen, 0);
                free_slots.push_back(q->slot);
                give_pages(q->pages, q->keyed(q->toks), q->mtp_ok);
                q->pages.clear();
                pages_note(q);
                q->slot = -1;
                waitq.push_back(std::move(*it));
                it = act.erase(it);
                continue;
            }

            if (!q->kv->save && !q->kv->park) {
                if (q->kv->state == 2) {
                    q->pending.insert(q->pending.begin(), q->toks.begin(), q->toks.end());
                    q->toks.clear();
                    q->fresh = true;
                    encode(q);
                } else {
                    q->mtp_ok = q->kv->mtp_ok;
                }

                printf("request %u: %s\n", q->id,
                       q->kv->state == 2 ? "snapshot missing or damaged, prefilling the whole prompt"
                       : q->kv->src == 1 ? "restored from DRAM"
                                         : "restored from disk");
            }

            q->kv.reset();
            ++it;
        }

        for (auto it = held.begin(); it != held.end();) {   // finished streams' slots and pages, once their snapshot is copied out
            if ((*it)->state) {
                kv_note(**it, (*it)->state);
                free_slots.push_back((*it)->slot);
                give_pages((*it)->pages, (*it)->tok, (*it)->mtp_ok);
                it = held.erase(it);
            } else {
                ++it;
            }
        }
        // (a copy into VRAM takes back the pages that still hold their tokens, rather than copying them)
        while (!waitq.empty() && !free_slots.empty() && nfree() >= need(waitq.front().get())) {
            qfn::Seq* q = waitq.front().get();
            q->slot = take_slot();
            q->wave = least(seqs());
            vector<kvs::Key> pk;
            vector<char> have;
            if (q->blob) {   // a parked stream: its state back from host memory
                claim_pages(q, q->keyed(q->toks), q->mtp_ok, pk, have);
                take_pages(q, need(q) - (int)q->pages.size());
                n_kept += std::count(have.begin(), have.end(), 1);
                n_back += have.size();
                q->sbuf = 0;
                q->kv = kv.unpark(q->slot, q->pages, q->toks, std::move(q->blob), std::move(pk), std::move(have));
                seq_note("resume", q, 0, q->max_new);
                kv_note(*q->kv, 0);
            } else if (q->admitted) {   // prefilled again after a reconfiguration
                take_pages(q, need(q));
                seq_note("reset", q, (int)q->pending.size(), q->max_new);
                encode(q);
            } else {   // a request: resumed from a snapshot of a prefix of its prompt if there is one
                const size_t np = q->pending.size();
                kvs::Key k;
                bool mtp = true;
                const int n = kv.on ? kv.match(q->keyed(q->pending), k, mtp, [&](int m) { return !q->splits(m); }) : 0;
                int kept = 0;
                if (n) {   // (the sequence waits for its copy)
                    q->toks.assign(q->pending.begin(), q->pending.begin() + n);
                    q->pending.erase(q->pending.begin(), q->pending.begin() + n);
                    q->fresh = false;
                    const vector<int> kt = q->keyed(q->toks);
                    claim_pages(q, kt, mtp, pk, have);
                    kept = (int)std::count(have.begin(), have.end(), 1);
                    q->kv = kv.restore(q->slot, q->pages, std::move(pk), std::move(have), k, kt, mtp);
                }

                take_pages(q, need(q) - (int)q->pages.size());
                printf("request %u: %zu prompt tokens%s, max %d new, slot %d, wave %d\n", q->id, np,
                       n ? (", the first " + to_string(n) + " from a snapshot, " + to_string(kept) + " of its " +
                            to_string(q->kv->pk.size()) + " pages still in VRAM").c_str()
                         : "",
                       q->max_new, q->slot, q->wave);
                seq_note("admit", q, (int)q->pending.size(), q->max_new);
                encode(q);
                if (q->kv)
                    kv_note(*q->kv, 0);
            }

            q->admitted = true;
            pages_note(q);
            act.push_back(std::move(waitq.front()));
            waitq.pop_front();
        }

        pump.active = (int)act.size();
        pump.queued = (int)waitq.size();

        // with nothing in flight: a reconfiguration or expert promotions
        bool waves_busy = false;
        for (auto& f : fl)
            waves_busy |= f.s != nullptr;
        bool any = waves_busy || !vsteps.empty() || !vqueue.empty() || pstep || (imager && imager->step);
        // nor a copy under way, or done since the loops above let go of theirs: its slot and pages are the old memory's
        any |= kv.inflight || !held.empty() || std::any_of(act.begin(), act.end(), [](auto& q) { return q->kv != nullptr; });
        if (!any && reconf_pending) {
            reconfigure();
            reconf_pending = false;
            for (auto& q : act)   // prefilled again: images a snapshot had covered
                encode(q.get());
            if (kv.on && kv.fp != kv_fp()) {   // other formats: other snapshots
                kv.fp = kv_fp();
                kv.reindex();
            }
        }

        if (!any && edits_pending && !reconf_pending) {
            switch_edits();
            edits_pending = false;
        }

        // RAM -> GPU streaming vision: run exclusively while waves are idle so wave 0 scratch VRAM is borrowed safely
        if (vis_stream && !waves_busy && vsteps.empty() && !vqueue.empty() && !reconf_pending && !edits_pending) {
            auto t = vqueue.front();
            vqueue.pop_front();
            Step* s = new Step;
            s->id = next_id++;
            s->wave = -1;
            s->t0 = now_ns();
            Job* j = add_job(s, gpu[venc.dev], K_VISION, -1);
            j->gpu = [&venc, t](Job&, void* st) { venc.encode(*t, (cudaStream_t)st); };
            vsteps[s] = t;
            submit(s);
        }
        const bool vis_want = vis_stream && (!vqueue.empty() || !vsteps.empty());

        // expert promotions alongside the steps: a plan when the last one is done and every step in flight began after it
        // Skip starting background promotions while any long prefill is active/pending so they don't steal PCIe bandwidth.
        if (!dense && !xc.upload && cfg.b("promote") && !pstep && !reconf_pending && !edits_pending) {
            bool clear = !std::any_of(act.begin(), act.end(), [](auto& q) { return q->pending.size() >= 256; });
            for (auto& f : fl)
                clear &= !f.s || (f.s->id > promo_fence && f.s->prefill < 256);
            if (clear && (pstep = xc.plan_promote(&io, gpu, next_id)))
                next_id++, submit(pstep);
        }

        // the image's next step; its kernels share a GPU of the language model's while that has work
        if (imager) {
            imager->lane->shared = !extra && (!act.empty() || !vsteps.empty());
            if (dreamer && g_mind.ready) {   // frames of a reply: the chosen one's, else dream_follow's, a prompt's only while none is written
                auto rank = [&](const qfn::Seq& q) {
                    return std::tuple(q.id == dream_pin, q.gen > 0, dream_end && q.id == g_mind.id, dream_longest ? q.toks.size() : 0, q.id);
                };
                qfn::Seq* f = nullptr;
                for (auto& q : act)
                    if (look.on && (!f || rank(*q) > rank(*f)))
                        f = q.get();
                g_mind.watch(f ? f->id : 0, f ? (int)f->toks.size() : 0);
                if (!look.on)
                    dreamt = 0;
                if (imager->q.empty() && (f ? f->gen > 0 : dreamt > 0)) {   // and one of where it ended
                    const uint32_t id = f ? f->id : dreamt;
                    imager->add(dreamer->frame(id, net.client, look));
                    dreamt = f ? id : 0;
                }
            }
            if (!reconf_pending && !edits_pending)
                imager->start(next_id);
            imager->flush();
        }

        // while some sequence decodes, prompt work on the last prefill_workers CPU workers (else all of them) and at most
        // prefill_kernels of its kernels in flight on each GPU, as on the GPU an image is made on
        {
            const bool decoding = std::any_of(act.begin(), act.end(), [](auto& q) { return q->pending.empty(); });
            const int c = decoding ? prefill_workers : 0;
            if (c != pool_cap)
                cpool.cap(pool_cap = c);
            for (GpuLane* g : gpu)
                g->prompt_cap = decoding || (imager && imager->step && imager->lane == g) ? prefill_kernels : 0;
        }

        // the idle waves, longest idle first, while stage 0 has room for another
        vector<int> idle;
        for (int w = 0; w < waves; w++)
            if (!fl[w].s)
                idle.push_back(w);
        std::sort(idle.begin(), idle.end(), [&](int a, int b) { return t_idle[a] < t_idle[b]; });
        for (int w : idle) {
            if (reconf_pending || edits_pending || vis_want || in_stage0() >= stage0_most())
                break;

            for (qfn::Seq* q : seqs()) {   // cancelled, or the context is full
                if (q->wave != w || q->fly || q->kv)
                    continue;

                if (!q->cancel && !(q->pending.empty() && q->toks.size() + 1 > (size_t)qfn::CTX))
                    continue;

                reply(q->id, true, q->cancel ? 3 : 4, -1, q->client);
                drop(q, q->cancel ? 3 : 4);
            }

            for (qfn::Seq* q : seqs()) {   // its pages full: another page, or parked while others wait (or no page is free)
                if (q->wave != w || q->fly || q->kv || !q->pending.empty() || q->next < 0 || q->toks.size() < q->pages.size() * KP)
                    continue;

                if (nfree() && (waitq.empty() || !kv.pin)) {
                    take_pages(q, 1);
                    pages_note(q);
                } else if (kv.pin) {
                    q->kv = kv.park(q->slot, q->sbuf, q->pages, q->toks, q->mtp_ok);
                    kv_note(*q->kv, 0);
                }
            }

            {
                // balance toward an even share: this idle wave's excess goes to the emptiest waves (they take it in their
                // next step), and idle waves' excess comes here. A sequence moves only while its wave is idle: it is in
                // no step then. Its state stays in its slot. QFN, while some wave has no prompt: the waves with one (or
                // running a prompt's chained chunk) hand all their decoding sequences to the others and take none, so a
                // prompt chunk's step carries no decode tokens that would wait for its CPU experts
                vector<char> pw(waves, 0);   // prompt waves
                for (auto& q : act)
                    pw[q->wave] |= !dense && !q->pending.empty();
                for (int v = 0; v < waves; v++)
                    pw[v] |= !dense && fl[v].s && fl[v].s->prefill == fl[v].s->tokens;
                int nw = waves - (int)std::count(pw.begin(), pw.end(), 1);   // waves that share out the rest
                prompting = nw < waves;
                if (!nw) {
                    std::fill(pw.begin(), pw.end(), 0);
                    nw = waves;
                } else if (adapt) {
                    vector<int> dec(waves, 0);
                    int all = 0;
                    for (auto& q : act)
                        if (q->pending.empty())
                            dec[q->wave]++, all++;
                    few = cpu_rows >= 0 && cpu_rows * all / ndev < (few ? 3.6 : 3.0);
                    for (; few && nw > ndev; nw--) {   // the emptiest ones hand theirs over as a prompt's wave does
                        int v = -1;
                        for (int i = 0; i < waves; i++)
                            if (!pw[i] && (v < 0 || dec[i] <= dec[v]))
                                v = i;
                        pw[v] = 1;
                    }
                }

                vector<int> n(waves, 0);   // sequences to share out per wave (prompt waves: their decoding ones)
                int nd = 0;
                for (auto& q : act)
                    if (!pw[q->wave] || q->pending.empty())
                        n[q->wave]++, nd++;
                const int share = (nd + nw - 1) / nw;
                auto out = [&](qfn::Seq* q) { return pw[q->wave] ? q->pending.empty() : n[q->wave] > share; };   // to move
                for (auto& q : act) {
                    int to = -1;   // the emptiest wave without a prompt
                    for (int v = 0; v < waves; v++)
                        if (!pw[v] && (to < 0 || n[v] < n[to]))
                            to = v;
                    if (q->wave == w && out(q.get()) && to != w && n[to] < share) {
                        n[w]--;
                        q->wave = to;
                        n[to]++;
                    }
                }

                for (auto& q : act) {
                    if (!pw[w] && n[w] < share && q->wave != w && !fl[q->wave].s && out(q.get())) {
                        n[q->wave]--;
                        q->wave = w;
                        n[w]++;
                    }
                }
            }

            auto segs = build(w, seqs(), true);
            if (!segs->empty())
                launch(w, segs);
        }

        // a prompt's next chunk on a still idle wave while its last one runs: the two chain per layer (rt/qfn.h Chain), so
        // one step's GPU work overlaps the other's CPU experts, and the GPUs pipeline one prompt
        for (int w : idle) {
            if (reconf_pending || edits_pending || vis_want || in_stage0() >= stage0_most())
                break;
            if (fl[w].s)
                continue;

            for (qfn::Seq* q : seqs()) {
                if (std::any_of(act.begin(), act.end(), [&](auto& o) { return o->wave == w && o.get() != q; }))
                    continue;   // another's home: it would wait for the chunk

                const int at = (int)(q->toks.size() + q->ahead.size());
                const int room = (int)(q->pages.size() * KP) - at;
                if (q->fly < 1 || q->fly >= cfg.i("prefill_overlap") || !q->chain || q->pending.empty() || q->kv || q->cancel ||
                    q->vis_wait() || room <= 0)
                    continue;

                int n = std::min({ (int)q->pending.size(), TMAX, room });
                for (int k : q->keep)   // a chunk ends at a cache point
                    if (k > at) {
                        n = std::min(n, k - at);
                        break;
                    }
                auto segs = make_shared<vector<qfn::Seg>>();
                vector<int> tk(q->pending.begin(), q->pending.begin() + n);
                q->pending.erase(q->pending.begin(), q->pending.begin() + n);
                const int nlog = q->pending.empty() ? 1 : 0;
                segs->push_back({ q, std::move(tk), nlog, 0, -1, nlog > 0, false, true });
                segs->back().chain_ok = chains(q, act.size());
                if (!q->pending.empty())
                    segs->back().follow = q->pending.front();
                launch(w, segs, q->chain);
                break;
            }
        }

        for (Step* s : retired)
            delete s;

        retired.clear();

        // finished steps: images encoded; the sampled tokens to their sequences and the front end
        for (Step* s : pump.wait(2)) {
            if (s == pstep) {
                pump.promoted(s);
                pump.account(s);
                delete s;
                pstep = nullptr;
                promo_fence = next_id - 1;
                continue;
            }

            if (imager && s == imager->step) {
                if (imager->done(pump.account(s)))
                    pump.note(F_MEM, spaces.json());
                delete s;
                continue;
            }

            if (auto it = vsteps.find(s); it != vsteps.end()) {
                pump.account(s);
                it->second->state = 1;
                vsteps.erase(it);
                delete s;
                continue;
            }

            const int w = finish(s, true);
            const int nsmp = (int)std::count_if(fl[w].segs->begin(), fl[w].segs->end(), [](const qfn::Seg& g) { return g.sample; });
            for (auto& g : *fl[w].segs) {
                if (!g.sample) {   // a prompt chunk that ends at a cache point: a snapshot there (the sequence waits for its copy)
                    qfn::Seq* q = g.sq;
                    if (g.prompt && !q->pending.empty() && !q->kv && kv.on &&
                        std::binary_search(q->keep.begin(), q->keep.end(), (int)q->toks.size()) &&
                        !kv.has(kv.key(q->keyed(q->toks).data(), (int)q->toks.size()))) {
                        q->kv = kv.save(q->slot, q->sbuf, q->pages, q->keyed(q->toks), q->mtp_ok);
                        kv_note(*q->kv, 0);
                    }

                    continue;
                }

                qfn::Seq* q = g.sq;
                bool done = false, forced = false;
                // a reasoning budget is spent after its tokens, at the end of a character
                auto spend = [&] {
                    if (q->think >= 0 && q->gen >= q->think && !std::binary_search(q->partial.begin(), q->partial.end(), q->next))
                        q->think = -1;
                };
                for (int t : kept(g)) {
                    if (t < 0 || done)
                        continue;

                    // a reasoning budget spent: the front end's close replaces the samples (an accepted draft, which ran,
                    // is never replaced: none is made for a token that may be forced)
                    spend();
                    if (q->think < 0 && !q->close.empty()) {
                        t = q->close.back();
                        q->close.pop_back();
                        forced = true;
                    } else if (t == q->think_end) {
                        q->think = -1;   // reasoning ended within its budget
                        q->close.clear();
                    }

                    q->gen++;
                    if (q->smp.presence || q->smp.frequency)
                        q->generated[t]++;
                    q->next = t;
                    const bool stop = std::find(q->stop.begin(), q->stop.end(), t) != q->stop.end();
                    done = stop || q->gen >= q->max_new;
                    reply(q->id, done, stop ? 1 : done ? 2 : 0, t, q->client);
                    if (done)
                        drop(q, stop ? 1 : 2);
                }

                if (!done) {
                    spend();
                    q->draft = forced || (q->think < 0 && !q->close.empty()) ? -1 : g.mdraft;   // a sample's draft
                    // the chain's further drafts: not with presence or frequency penalties (a row's would need every
                    // sample before it), nor while a reasoning budget may force a token
                    q->more.clear();
                    if (q->draft >= 0 && q->think < 0 && q->close.empty() && !q->smp.presence && !q->smp.frequency)
                        q->more = g.mmore;
                    q->stand.assign(g.mstand.begin(), g.mstand.begin() + std::min(g.mstand.size(), 1 + q->more.size()));
                    q->cbin = q->fbin = -1;
                    q->own = q->draft;
                    q->found.clear();
                    if (qfn::copy_depth && q->draft >= 0)
                        copy_drafts(q, nsmp, act.size());
                }
                if (done)   // dropped: q is gone
                    continue;

                // the end of its prompt, unless a cache point is a few tokens before it (a chat's generation prompt:
                // running them again costs a step, a snapshot another copy of the slot's state)
                const int end = (int)q->toks.size();
                const bool soon = std::any_of(q->keep.begin(), q->keep.end(), [&](int k) { return k < end && end - k <= 16; });
                if (g.prompt && !soon && kv_worth(q)) {
                    q->kv = kv.save(q->slot, q->sbuf, q->pages, q->keyed(q->toks), q->mtp_ok);
                    kv_note(*q->kv, 0);
                }
            }

            fl[w].segs.reset();
        }
    }
    };

    return info->arch == Arch::DSF   ? run(DsfArch{})
           : info->arch == Arch::INK ? run(InkArch{})
           : info->arch == Arch::GLM ? run(GlmArch{})
           : info->arch == Arch::M5N ? run(M5nArch{})
           : info == &qwen4_35b      ? run(QfnArchT<qfn::A3B>{})
                                     : run(QfnArch{});
}
