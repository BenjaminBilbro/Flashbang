#pragma once
// QFN 3.8 on the runtime: pipeline stages (a layer range per GPU: dense path with fbcu GEMMs + rt/ops.cu, routing,
// the resident experts), CPU or uploaded experts on cache misses, embedding and n-gram reads on the IO lane. A step is
// a batch of segments (token runs of sequences, each with a state slot) for one wave; each wave has its own
// workspaces, the slots are shared. Same math as rt/ref.cpp (RUNTIME.md 2.1). ModelT and PipeT take a model's shape
// (model/qwen-*.h: Flash, A3B); Model and Pipe are Qwen3.8 Flash Next's.
#define FB_ISA FB_SCALAR
#define FB_NS fbm
#include "../src/std.h"
#include "../src/formats/all.h"
#include "core.h"
#include "lanes.h"
#include "mem.h"
#include "graphs.h"
#include "mind.h"
#include "experts.h"
#include "kvstore.h"
#include "ops.h"
#include "dflash_ops.h"
#include "copy.h"
#include "cpugemm.h"
#include "glue.h"
#include "vision.h"
#include "../cuda/fbcu.h"
#include "../model/qwen-3.8-flash-next.h"
#include "../model/qwen-4-35b-a3b.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <unordered_map>
#include <unordered_set>

namespace qfn {

// the models' shapes: model/qwen-3.8-flash-next.h (Flash), model/qwen-4-35b-a3b.h (A3B)

// the step's limits
constexpr int TMAX = MT;   // tokens per step
constexpr int LMAX = MS;   // logit rows per step
inline int& CTX = context_tokens;
inline int mtp_depth = 1;        // MTP drafts a step at most: the MTP layer chained on its own output (mtp_depth)
inline float mtp_min_p = 0.5f;   // a chained draft's draft-head probability needed to run it (mtp_min_p)
inline int mtp_chain = 4;        // chained drafts only in the first this many slots, while at most this many streams run
inline bool mtp_q8 = false;      // the MTP layer's bf16 matrices as Q8_0 copies (mtp_q8)
inline bool mtp_head_q4 = false;   // the draft head as a Q4_0 copy (mtp_head_q4)
inline bool sample_cands = true;   // sampling from the GPU's candidates when that is exact (sample_candidates)
inline bool dflash = false;        // drafts by the package's DFlash2 drafter, not the MTP layer (dflash)

using fbr::Tensor;

// n values of a weight row in format t, dequantized to f32 (the fbop scalar decoders)
inline void deq(fb::Type t, const uint8_t* row, int n, float* out) {
    fbm::with_type(t, [&]<class T>() {
        for (int k = 0; k < n; k += 32) {
            if constexpr (T::kInt) {
                int8_t q[32];
                float s[8], m[8];
                T::dec_ref(row, k, q, s, m);
                for (int e = 0; e < 32; e++)
                    out[k + e] = q[e] * s[e / 4] + (T::kMin ? m[e / 4] : 0.0f);
            } else {
                T::decf_ref(row, k, out + k);
            }
        }
    });
}

// one activation row of n floats, quantized to format t for the CPU GEMM
inline void quant_act(int t, const float* x, uint8_t* d, int n) {
    if (t == fb::T_Q8_K || t == fb::T_Q8_0) {
        g_glue.quant(t, x, d, n);
        return;
    }

    fbm::with_type((fb::Type)t, [&]<class T>() {
        if constexpr (requires { T::quant_ref(x, d, n); })
            T::quant_ref(x, d, n);
    });
}

// a weight's rows (n rows of k values in format t, ld bytes each) requantized to Q8_0 or Q4_0 (x = d (q - 8), d the
// block's extreme / -8, as llama.cpp's), for the MTP layer's lighter copies; returns the new row bytes
inline size_t requant(int t, const uint8_t* src, size_t ld, int n, int k, int to, vector<uint8_t>& out) {
    const size_t nb = (size_t)k / 32 * (to == fb::T_Q8_0 ? 34 : 18);
    out.assign(nb * n + 16, 0);   // and the GEMV's readable tail
    vector<float> x(k);
    for (int r = 0; r < n; r++) {
        deq((fb::Type)t, src + r * ld, k, x.data());
        uint8_t* d = out.data() + r * nb;
        if (to == fb::T_Q8_0) {
            quant_act(fb::T_Q8_0, x.data(), d, k);
            continue;
        }

        for (int b = 0; b < k / 32; b++, d += 18) {
            const float* v = x.data() + b * 32;
            float mx = 0;
            for (int j = 0; j < 32; j++)
                if (std::fabs(v[j]) > std::fabs(mx))
                    mx = v[j];
            const float s = mx / -8, id = s ? 1 / s : 0;
            const uint16_t h = fbm::f16_from_soft(s);
            memcpy(d, &h, 2);
            for (int j = 0; j < 16; j++) {
                const int lo = std::min(15, (int)(v[j] * id + 8.5f)), hi = std::min(15, (int)(v[j + 16] * id + 8.5f));
                d[2 + j] = (uint8_t)(lo | hi << 4);
            }
        }
    }

    return nb;
}

}   // namespace qfn

// the CPU expert GEMM
void cpu_gemm(int wt, const uint8_t* W, size_t ldw, const float* X, int M, int K, float* Y, int N) {
    thread_local vector<uint8_t> scratch;
    cpug::gemm(wt, W, ldw, X, M, K, Y, N, scratch, qfn::quant_act);
}

namespace qfn {

inline float sigm(float x) {
    if (x >= 0)
        return 1.0f / (1.0f + std::exp(-x));

    float e = std::exp(x);
    return e / (1.0f + e);
}

inline float silu(float x) {
    return x * sigm(x);
}

// a weight matrix: N rows of K values in format `type`, ld bytes a row; p is its device copy (or the host's)
struct Wt {
    const uint8_t* p = nullptr;
    int type = 0;
    size_t ld = 0;
    int K = 0, N = 0;
};

// a request's sampling parameters (the OpenAI / llama.cpp ones)
struct Sampling {
    float temp = 0;   // 0: greedy
    float top_p = 1;
    int top_k = 0;   // 0: no limit
    float min_p = 0;
    float presence = 0;   // penalties on generated tokens
    float frequency = 0;
    float repeat = 1;         // repetition penalty over the last repeat_last_n tokens (1: off)
    int repeat_last_n = 64;   // -1: the whole sequence
};

// two steps in flight with chunks of one prompt: the later one's slot-state work waits for the earlier one's (each layer's
// mixer, NL the MTP pass, NL + 2 the n-gram conv), and its last job (NL + 1) for the conductor to finish the earlier step
// (its tokens are then in toks)
struct Chain {
    std::mutex mu;
    bool done[64] = {};   // (any model's layers + 3)
    Job* wait[64] = {};

    void signal(int i) {
        Job* j;
        {
            lock_guard lk(mu);
            done[i] = true;
            j = wait[i];
        }

        if (j)
            release(j);
    }

    void after(int i, Job* j) {   // at plan time, before the step is submitted
        lock_guard lk(mu);
        if (!done[i]) {
            wait[i] = j;
            j->wait++;
        }
    }
};

// a sequence: a request's stream (or a test case)
struct Seq {
    uint32_t id = 0;
    uint64_t client = 0;
    int slot = 0;          // its state slot on every stage
    int wave = 0;          // the wave its steps run in
    vector<int> toks;      // every token run so far
    vector<int> pending;   // prompt tokens not yet run
    int fly = 0;           // steps in flight with it
    vector<int> ahead;     // the prompt tokens of those steps, after toks
    shared_ptr<Chain> chain;   // its latest step's, while a prompt chunk can follow it
    vector<int> stop;      // stop tokens
    int max_new = 0;       // tokens to generate at most
    int gen = 0;           // tokens generated so far
    int next = -1;         // the last sampled token, which the next step runs (-1: none yet)
    Sampling smp;
    std::mt19937 rng;
    bool cancel = false;                // cancelled by the front end
    bool fresh = true;                  // the slot's state is reset by the next step
    int draft = -1;                     // the draft for the token after next, the drafter's or copied (-1: none)
    vector<int> more;                   // further drafts after it (the MTP chain, DFlash2's block, copied)
    vector<float> stand;                // the chance draft, more[0] .. each stand with every one before it (DSpark,
                                        // DFlash2, copied; empty: verify them all)
    int sbuf = 0;                       // the current recurrent-state buffer (of a drafting slot); dense models: its undo log's rows that stood
    vector<int> pages;                  // its KV pages, in order (rt/ops.h: KP tokens each)
    bool admitted = false;              // it has had a slot (the front end knows it)
    shared_ptr<vector<uint8_t>> blob;   // parked: its state, in host memory until it gets a slot again
    uint32_t mix = 0;                   // its tokens ran: 0 stock, 1 abliterated, else (switched on the way) a value of its own
    bool mtp_ok = true;                 // the MTP layer saw every position so far (its KV cache is whole; DFlash2: its ring): may draft
    shared_ptr<kvs::Task> kv;           // a snapshot copy of this sequence's state in flight (rt/kvstore.h): it waits
    CopyIndex cidx;                     // its context, for copied drafts (rt/copy.h)
    int cbin = -1;                      // draft and more are copied, with this calibration bin (-1: the model's)
    vector<int> found;                  // calibration, verified or not: the drafts copied for the next step, their
    int fbin = -1, own = -1;            // bin (-1: none) and the drafter's first draft (-1: none)

    // its images: each in place of its pad tokens from position p0, a grid of nx x ny embeddings (the task's)
    struct Image {
        int p0, nx, ny;
        shared_ptr<vis::Task> task;
        uint64_t hash;       // of its pixels
        bool sent = false;   // its encoding submitted (not for an image a snapshot restores)
    };

    // tokens as snapshot keys see them: an image's pads become values of its pixels' hash (never a vocabulary id), and the
    // first token one of mix's, unless every token ran as the stock model
    vector<int> keyed(const vector<int>& t) const {
        vector<int> k = t;
        if (mix && !k.empty())
            k[0] = (int)(0x80000000u | (k[0] * 0x9e3779b9u + mix));
        for (auto& im : imgs)
            for (int i = im.p0; i < std::min(im.p0 + im.nx * im.ny, (int)k.size()); i++) {
                uint64_t z = im.hash + (uint64_t)(i - im.p0 + 1) * 0x9e3779b97f4a7c15ull;   // splitmix64
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
                k[i] = (int)(0x80000000u | (uint32_t)(z ^ (z >> 31)));
            }
        return k;
    }

    // n tokens end inside an image
    bool splits(int n) const {
        for (auto& im : imgs)
            if (n > im.p0 && n < im.p0 + im.nx * im.ny)
                return true;
        return false;
    }

    vector<Image> imgs;
    vector<int> keep;         // prompt positions to snapshot at (the front end's cache points), ascending
    bool cache_ends = true;   // no cache points, or the prompt's end is explicitly requested too
    int min_new = 0;          // no stop token among this many first tokens
    // a reasoning budget (the front end's: it opens the model's thinking and chooses the words that end it): once think
    // tokens are generated without think_end, the next ones are close instead of samples
    int think = -1;           // the budget while reasoning may run on (-1: spent, ended or none)
    int think_end = -1;       // the token that ends reasoning
    vector<int> close;        // reversed: forced from the back once the budget is spent
    vector<int> partial;      // tokens that end inside a character, ascending: the budget is not spent after one
    unordered_map<int, int> generated;
    vector<pair<int, float>> bias;
    int nv = Flash::NV;   // its model's vocabulary (a logits row)

    // its next step's rows sample from their best k logits with nothing adjusting them (adjust returns them as they are)
    bool plain(int k) const {
        return gen >= min_new && bias.empty() && !smp.presence && !smp.frequency && smp.repeat == 1 &&
               (smp.temp <= 0 || (smp.top_k >= 1 && smp.top_k <= k));
    }

    const float* adjust(const float* lo, vector<float>& row, const vector<int>& input, int ninput, int k, int extra) const {
        if (gen + k >= min_new && bias.empty() && !smp.presence && !smp.frequency && smp.repeat == 1)
            return lo;

        if (lo != row.data())
            std::copy(lo, lo + nv, row.data());
        for (auto [t, b] : bias)
            row[t] += b;
        if (smp.repeat != 1) {
            const int n = (int)toks.size() + ninput, first = smp.repeat_last_n < 0 ? 0 : std::max(0, n - smp.repeat_last_n);
            unordered_set<int> seen;
            for (int i = first; i < n; i++) {
                const int t = i < (int)toks.size() ? toks[i] : input[i - toks.size()];
                if (!seen.insert(t).second)
                    continue;

                row[t] = row[t] < 0 ? row[t] * smp.repeat : row[t] / smp.repeat;
            }
        }

        if (smp.presence || smp.frequency) {
            for (auto [t, count] : generated)
                row[t] -= smp.presence + smp.frequency * count;
            if (k)
                row[extra] -= (generated.count(extra) ? 0 : smp.presence) + smp.frequency;
        }

        if (gen + k < min_new)
            for (int t : stop)
                row[t] = -INFINITY;
        return row.data();
    }

    // an image still to run and not encoded yet: the sequence waits
    bool vis_wait() const {
        for (auto& im : imgs)
            if (im.p0 + im.nx * im.ny > (int)toks.size() && !im.task->state)
                return true;
        return false;
    }

    // the rotary position (t, row, col) of position p: an image's tokens share its t and add their row and column; the
    // text after it goes on max(nx, ny) later
    void rope(int p, int* r) const {
        int shift = 0;
        for (auto& im : imgs) {
            const int n = im.nx * im.ny;
            if (p < im.p0)
                break;

            if (p < im.p0 + n) {
                const int t = im.p0 - shift, k = p - im.p0;
                r[0] = t;
                r[1] = t + k / im.nx;
                r[2] = t + k % im.nx;
                return;
            }

            shift += n - std::max(im.nx, im.ny);
        }

        r[0] = r[1] = r[2] = p - shift;
    }

    // the image embedding of position p, or null (text)
    const float* erow(int p) const {
        for (auto& im : imgs)
            if (p >= im.p0 && p < im.p0 + im.nx * im.ny)
                return im.task->emb.data() + (size_t)(p - im.p0) * im.task->nout;
        return nullptr;
    }
};

// One sequence's tokens in a step: a decode token or a prompt chunk, with logits for its last nlog rows (hlogits rows
// lrow0 ..), sampled into out. With drafts the tokens are [next, draft, more ..] and every row gets logits: row k is
// sampled while every draft before it stood, and draft k + 1 stands when row k samples it; acc tokens are kept, outs
// holds their samples (out = outs[0], out2 = outs[1]).
struct Seg {
    Seq* sq;
    vector<int> tok;
    int nlog = 0;          // rows with logits (the last ones)
    int lrow0 = 0;         // its first logit row in the step
    int out = -1;          // the token sampled from the last row (row 0 with a draft)
    bool sample = false;   // sample a token: a decode step, or the end of a prompt
    bool fresh = false;    // the slot's state is reset first
    bool prompt = false;   // a prompt chunk
    int draft = -1;        // the draft run as the second token (-1: none)
    int follow = -1;       // the token after the last row when known at plan time (a prompt chunk that does not end
                           // its prompt)
    int p0 = 0;            // the position of tok[0]
    int prev[3] = { -1, -1, -1 };   // the tokens at p0 - 1, p0 - 2 and p0 - 3 (-1: none)
    int out2 = -1;         // a kept draft: the token sampled from row 1
    int acc = 1;           // tokens kept: 1 + the drafts that stand
    int mfull = -1;        // its draft row in the MTP pass (-1: none)
    int mdraft = -1;       // the MTP's draft for the next step (-1: none)
    vector<int> outs;      // with drafts: the samples of the kept rows
    vector<int> mmore;     // the MTP chain's further drafts for the next step
    vector<float> mstand;  // DSpark: its drafts' chances (as Seq::stand)
    int mchain = 0;        // its chain levels whose positions its pages hold
    bool chain_ok = false;   // its MTP chain's drafts may be verified (a chain slot while few streams run): the chain runs
    int cbin = -1;           // its drafts are copied, with this calibration bin (-1: the model's)
};

// The DFlash2 drafter (dflash; rt/dflash_ops.h, RUNTIME.md 2.1) of shape S, in one wave's view of a stage (m: ModelT,
// dn::Model; their gemm, lm head, logits, sampling candidates, tensors and graphs): every stage taps the target layers it
// holds; the last turns every row of every step into context K and V in its slot's ring and, after sampling, runs a block
// of BS rows after each drafting segment's last kept token: 5 layers over the ring and the block, the lm head's best TOPK
// candidates of each position, the selector's walk through them
template <class S> struct Dflash {
    static constexpr int D = S::D, TB = S::TB, BS = dfl::BS, NT = dfl::NT, NDM = S::NDM, LMAX = S::MSR;
    static constexpr size_t RB = S::RB;
    static size_t t2() { return (size_t)(LMAX == MS ? MT : step_tokens) + 2; }   // rows of its model's steps

    struct Layer {
        Wt attn_norm, qkv, q_norm, k_norm, o, attn_base, attn_dyn;   // attention (q | k | v rows) and its convolution
        Wt ffn_norm, gate_up, down, ffn_base, ffn_dyn;               // the SwiGLU (gate | up rows) and its convolution
    };
    Layer L[dfl::NL];
    Wt fc, hnorm, onorm;        // the taps' fusion and its norm, the output norm
    Wt selh, prev, next;        // the selector: the hidden row's gate projection, the predecessor and successor codebooks
    int tapped[NT] = {};        // the tapped layers
    float eps = 1e-6f, theta = 1e7f;
    vector<float> mask;         // the mask token's embedding: the block's rows after the first
    float* taps = nullptr;      // the step's rows' taps [T2][NT][D] (every stage)
    void* ring = nullptr;       // the drafting slots' context K and V, bf16 [slot][layer][RING][K | V][KVW]
    float *c = nullptr, *cn = nullptr, *ckv = nullptr;   // the context rows: fused, normed; each layer's K | V [NL][T2]
    float *x = nullptr, *xn = nullptr, *xc = nullptr, *y = nullptr;   // block rows: residual, normed, convolved, a sublayer's
    float *dyn = nullptr, *qkv = nullptr, *ao = nullptr, *gu = nullptr, *h = nullptr;   // conv coefficients, q | k | v, ...
    float *hs = nullptr, *gs = nullptr, *part = nullptr;   // the rows after each block's first, their selector gates; attention
    int* did = nullptr;         // the drafts [BS][NDM] (row 0: each block's first token)
    float* conf = nullptr;      // their probabilities over the TOPK
    Meta *md = nullptr, *hm = nullptr;   // the block rows' meta (device, pinned)
    float *hx = nullptr, *hconf = nullptr, *htaps = nullptr;   // pinned: the block rows, the probabilities, the taps' carry
    float* hmind = nullptr;                                    // pinned: the rows for g_mind
    int* hdid = nullptr;

    // a draft's chance to stand: the share of verified drafts with its probability that stood (10 bins, from a prior of
    // p^2), as Inkling's; each slot's latest drafts' probabilities, for the step verifying them
    struct Calib {
        std::mutex mu;
        double n[10], a[10];
        Calib() {
            for (int b = 0; b < 10; b++) {
                const double p = (b + 0.5) / 10;
                n[b] = 8;
                a[b] = 8 * p * p;
            }
        }
        float at(float p) {
            lock_guard l(mu);
            const int b = std::clamp((int)(p * 10), 0, 9);
            return (float)(a[b] / n[b]);
        }
        void add(float p, bool stood) {
            lock_guard l(mu);
            const int b = std::clamp((int)(p * 10), 0, 9);
            n[b]++;
            a[b] += stood;
            if (n[b] > 2000) {
                n[b] /= 2;
                a[b] /= 2;
            }
        }
    } cal;
    vector<std::array<float, BS>> raw;

    // its weights (last: the stage that runs it): its manifest's, joined to the model's (main.cpp checked its shape)
    template <class M> void init(M& m, bool last) {
        auto& t = m.tc.model;
        for (int k = 0; k < NT; k++)
            tapped[k] = (int)t.hpi("dflash2.target_layers", k);
        eps = (float)t.hpf("dflash2.rms_eps");
        theta = (float)t.hpf("dflash2.rope_theta");
        if (!last)
            return;

        fc = m.w("dflash.fc.weight");
        hnorm = m.w("dflash.hidden_norm.weight");
        onorm = m.w("dflash.output_norm.weight");
        selh = m.w("dflash.selector_hidden.weight");
        prev = m.w("dflash.selector_prev.weight");
        next = m.w("dflash.selector_next.weight");
        for (int l = 0; l < dfl::NL; l++) {
            const string b = "dflash.blk." + to_string(l) + ".";
            Layer& d = L[l];
            d.attn_norm = m.w(b + "attn_norm.weight");
            d.qkv = m.w(b + "attn_qkv.weight");
            d.q_norm = m.w(b + "attn_q_norm.weight");
            d.k_norm = m.w(b + "attn_k_norm.weight");
            d.o = m.w(b + "attn_output.weight");
            d.attn_base = m.w(b + "attn_conv_base");
            d.attn_dyn = m.w(b + "attn_conv_proj.weight");
            d.ffn_norm = m.w(b + "ffn_norm.weight");
            d.gate_up = m.w(b + "ffn_gate_up.weight");
            d.down = m.w(b + "ffn_down.weight");
            d.ffn_base = m.w(b + "ffn_conv_base");
            d.ffn_dyn = m.w(b + "ffn_conv_proj.weight");
        }

        const Tensor& te = t.get("token_embd.weight");
        mask.resize(D);
        deq(te.type, te.row((int)t.hpi("dflash2.mask_token_id")), D, mask.data());
        raw.assign(m.nslot, {});
    }

    // its workspace; dv(floats, label) returns a device buffer
    template <class F> void buffers(F dv, bool last) {
        taps = dv(t2() * NT * D, "DFlash2: taps");
        if (!last)
            return;

        c = dv(t2() * D, "DFlash2: context");
        cn = dv(t2() * D, "DFlash2: context");
        ckv = dv(dfl::NL * t2() * 2 * S::KVW, "DFlash2: context");
        x = dv(LMAX * D, "DFlash2: block");
        xn = dv(LMAX * D, "DFlash2: block");
        xc = dv(LMAX * D, "DFlash2: block");
        y = dv(LMAX * D, "DFlash2: block");
        hs = dv(LMAX * D, "DFlash2: block");
        dyn = dv(LMAX * S::DYN, "DFlash2: block");
        qkv = dv(LMAX * S::QKV, "DFlash2: block");
        ao = dv(LMAX * S::NH * dfl::HD, "DFlash2: block");
        gu = dv(LMAX * 2 * S::FF, "DFlash2: block");
        h = dv(LMAX * S::FF, "DFlash2: block");
        gs = dv(LMAX * dfl::RANK, "DFlash2: block");
        part = dv(S::PART, "DFlash2: attention");
        did = (int*)dv(BS * NDM, "DFlash2: drafts");
        conf = dv(BS * NDM, "DFlash2: drafts");
        md = (Meta*)dv(sizeof(Meta) / 4, "DFlash2: drafts");
    }

    template <class F> void state_buffers(F dv, int n2) { ring = dv((n2 * S::RB + 3) / 4, "DFlash2: context rings"); }

    // its pinned staging, hp(floats, label) (first: the stage holds layer 0, no earlier taps), and that of a stage in bytes
    template <class F> void staging(F hp, bool first) {
        hm = (Meta*)hp(sizeof(Meta) / 4, "staging: DFlash2");
        hx = hp(LMAX * D, "staging: DFlash2");
        hdid = (int*)hp(BS * NDM, "staging: DFlash2");
        hconf = hp(BS * NDM, "staging: DFlash2");
        if (!first)
            htaps = hp(t2() * NT * D, "staging: DFlash2 taps");
        if (g_mind.ready)
            hmind = hp(Mind::STEP * NT * D, "staging: DFlash2 taps");
    }
    static size_t pinned_bytes(bool last) { return (t2() * NT * D + (last ? LMAX * D + 2 * BS * NDM + (g_mind.ready ? Mind::STEP * NT * D : 0) : 0)) * 4 + (last ? sizeof(Meta) : 0); }

    // ---- GPU pieces

    // layer l's tap, if it has one: the T rows in (of TB branches)
    void tap(const float* in, int l, int T, cudaStream_t st) {
        for (int k = 0; k < NT; k++)
            if (tapped[k] == l)
                df_tap<S>(in, taps, k, T, st);
    }

    // the context of the step's T rows (their taps): K and V of each layer from RMSNorm(W_fc taps), the K RMS-normed per
    // head and rotated, into their slots' rings (rows of slots past n2: none)
    template <class M> void seed(M& m, int T, cudaStream_t st) {
        m.gemm(fc, taps, c, T, st);
        op_rms(c, D, cn, D, (const float*)hnorm.p, 1, T, D, eps, st);
        const size_t ls = t2() * 2 * S::KVW;
        DfNorms kn;
        for (int l = 0; l < dfl::NL; l++) {
            Wt w = L[l].qkv;   // its k | v rows
            w.p += (size_t)S::NH * dfl::HD * w.ld;
            w.N = 2 * S::KVW;
            m.gemm(w, cn, ckv + l * ls, T, st);
            kn.w[l] = (const float*)L[l].k_norm.p;
        }
        df_ctx<S>(ckv, ls, kn, eps, theta, ring, m.n2, T, m.md, st);
    }

    // the drafter over the nd blocks of the draft rows (md, x; RUNTIME.md 2.1). Each layer: a = RMSNorm(x), its
    // convolution's coefficients W_c a, attention over the convolved a (side 0) into x through side 1; the same around the
    // SwiGLU. Then the output norm, the lm head's candidates of each row after the block's first, and the selector's walk:
    // the drafts and their probabilities into did, conf
    template <class M> void pass(M& m, int nd, cudaStream_t st) {
        const int n = nd * BS, nr = nd * (BS - 1);
        auto fp = [](const Wt& t) { return (const float*)t.p; };
        for (int l = 0; l < dfl::NL; l++) {
            const Layer& d = L[l];
            op_rms(x, D, xn, D, fp(d.attn_norm), 1, n, D, eps, st);
            m.gemm(d.attn_dyn, xn, dyn, n, st);
            df_conv<S>(xn, dyn, fp(d.attn_base), 0, xc, false, n, st);
            m.gemm(d.qkv, xc, qkv, n, st);
            df_qk<S>(qkv, fp(d.q_norm), fp(d.k_norm), eps, theta, n, md, st);
            df_attn<S>(qkv, ring, l, ao, nd, md, part, st);
            m.gemm(d.o, ao, y, n, st);
            df_conv<S>(y, dyn, fp(d.attn_base), 1, x, true, n, st);
            op_rms(x, D, xn, D, fp(d.ffn_norm), 1, n, D, eps, st);
            m.gemm(d.ffn_dyn, xn, dyn, n, st);
            df_conv<S>(xn, dyn, fp(d.ffn_base), 0, xc, false, n, st);
            m.gemm(d.gate_up, xc, gu, n, st);
            df_swiglu<S>(gu, h, n, st);
            m.gemm(d.down, h, y, n, st);
            df_conv<S>(y, dyn, fp(d.ffn_base), 1, x, true, n, st);
        }
        op_rms(x, D, xn, D, fp(onorm), 1, n, D, eps, st);
        op_gather_rows(xn, D, nr, hs, md, st);
        m.gemm(m.out, hs, m.logits, nr, st);
        m.gemm(selh, hs, gs, nr, st);
        op_sample_cand(m.logits, nr, m.out.N, dfl::TOPK, m.chist, m.csel, M::CCAP, m.cval, m.cidx, m.ccnt, st);
        df_walk(m.cval, m.cidx, m.ccnt, M::CCAP, gs, prev.p, next.p, did, conf, NDM, nd, st);
    }

    // its graphs of T rows: the context (key), and the pass over T / BS blocks (key + 1)
    template <class M> void prepare_graphs(M& m, int T, int key, cudaStream_t st) {
        m.run(key, T, st, [&](cudaStream_t q) { seed(m, T, q); });
        if (T % BS == 0 && T / BS <= NDM)
            m.run(key + 1, T, st, [&](cudaStream_t q) { pass(m, T / BS, q); });
    }

    // ---- CPU pieces

    // FB_DFLASH_DUMP=<file>: each step's rows appended (int32 position, token, slot, then the NT x D f32 taps), for
    // tool/dflash_ref.py; <file>.drafts: each block's int32 slot, position, first token, BS - 1 drafts, then their f32
    // probabilities
    static const char* dump_file() {
        static const char* f = getenv("FB_DFLASH_DUMP");
        return f;
    }
    void dump_rows(int device, const Meta& sm, const int* tok, int T) {
        vector<float> v((size_t)T * NT * D);
        int d0 = 0;
        CK(cudaGetDevice(&d0));
        CK(cudaSetDevice(device));
        CK(cudaMemcpy(v.data(), taps, v.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(d0));
        static std::mutex mu;   // (the waves' steps, a prompt's chunks among them, dump side by side)
        lock_guard lk(mu);
        if (FILE* f = fopen(dump_file(), "ab")) {
            for (int t = 0; t < T; t++) {
                const int32_t r[3] = { sm.pos[t], tok[t], sm.slot[t] };
                fwrite(r, 4, 3, f);
                fwrite(v.data() + (size_t)t * NT * D, 4, NT * D, f);
            }
            fclose(f);
        }
    }
    void dump_drafts(int nd) {
        static std::mutex mu;   // (the waves' steps side by side)
        lock_guard lk(mu);
        if (FILE* f = fopen((string(dump_file()) + ".drafts").c_str(), "ab")) {
            for (int g = 0; g < nd; g++) {
                int32_t r[2 + BS];
                float p[BS - 1];
                r[0] = hm->sslot[g];
                r[1] = hm->pos[hm->s0[g]];
                for (int i = 0; i < BS; i++)
                    r[2 + i] = hdid[i * NDM + g];
                for (int i = 1; i < BS; i++)
                    p[i - 1] = hconf[i * NDM + g];
                fwrite(r, 4, 2 + BS, f);
                fwrite(p, 4, BS - 1, f);
            }
            fclose(f);
        }
    }

    // the draft rows of the segments ds (each sampled; after sampling): a block after the segment's last kept token at
    // positions P .. P + BS - 1 (P after it), the first the token sampled after it (its embedding), the others the mask
    // token's; the head's rows the ones after each block's first. Into hm, hx and hdid
    void plan(const Tensor& te, const vector<Seg>& sg, const vector<int>& ds) {
        Meta& M = *hm;
        meta_init(M);
        int t = 0;
        for (int g = 0; g < (int)ds.size(); g++) {
            const Seg& sq = sg[ds[g]];
            const int kept = sq.draft >= 0 ? sq.acc : (int)sq.tok.size();
            const int P = sq.p0 + kept, nx = sq.draft >= 0 ? sq.outs.back() : sq.out;
            M.s0[g] = t;
            M.sn[g] = BS;
            M.sslot[g] = sq.sq->slot;
            M.sbuf[g] = 0;
            M.ckpt[g] = -1;
            M.poff[g] = 0;
            hdid[g] = nx;
            for (int i = 0; i < BS; i++, t++) {
                M.pos[t] = M.rp[t][0] = M.rp[t][1] = M.rp[t][2] = P + i;
                M.slot[t] = sq.sq->slot;
                M.tseg[t] = g;
                if (i) {
                    M.lrow[g * (BS - 1) + i - 1] = t;
                    memcpy(hx + (size_t)t * D, mask.data(), D * 4);
                } else {
                    deq(te.type, te.row(nx), D, hx + (size_t)t * D);
                }
            }
        }

        M.T = t;
        M.nseg = (int)ds.size();
        M.nlog = M.nseg * (BS - 1);
        M.n2 = M.nc = 0;
    }

    // each draft reached by a verified segment: whether it stood
    void stood(const Seg& g) {
        for (int k = 1; k < (int)g.tok.size() && k <= g.acc; k++)
            cal.add(raw[g.sq->slot][k], g.outs[k - 1] == g.tok[k]);
    }

    // ---- a step's jobs (P: a pipe; h its last stage)

    // into the last stage, before its first layer l: the taps of the earlier ones, uploaded by ups
    template <class P> static void carry(Step* s, P& pipe, int l, int T, Job* prev, vector<Job*>& ups) {
        auto* m = &pipe.at(l);
        for (int k = 0; k < NT; k++) {
            if (m->df.tapped[k] >= l)
                continue;
            auto* from = &pipe.at(m->df.tapped[k]);
            const size_t o = (size_t)k * D, pitch = (size_t)NT * D * 4;
            auto copy = [&](GpuLane* on, int dir, float* dst, const float* src) {
                Job* j = add_job(s, on, K_COPY, l, dir);
                j->what = C_RESIDUAL;
                j->aux = (uint32_t)((size_t)T * D * 4);
                j->gpu = [dst, src, pitch, T](Job&, void* st) {
                    CK(cudaMemcpy2DAsync(dst, pitch, src, pitch, (size_t)D * 4, T, cudaMemcpyDefault, (cudaStream_t)st));
                };
                return j;
            };
            Job* down = copy(from->g, 2, m->df.htaps + o, from->df.taps + o);
            edge(prev, down);
            Job* up = copy(m->g, 1, m->df.taps + o, m->df.htaps + o);
            edge(down, up);
            ups.push_back(up);
        }
    }

    // the followed sequence's last rows of the step to g_mind, after `after`
    template <class M> static void mind_job(Step* s, M* h, CpuLane* cpu, const vector<Seg>& sg, shared_ptr<vector<int>> tok, Job* after) {
        const uint32_t id = g_mind.id;
        if (!id || !h->df.hmind)
            return;

        int r = 0;
        for (const Seg& g : sg) {
            r += (int)g.tok.size();
            if (g.sq->id != id)
                continue;

            const int n = std::min((int)g.tok.size(), Mind::STEP), a = r - n;
            const size_t w = NT * D;
            Job* down = add_job(s, h->g, K_COPY, -1, 2);
            down->what = C_RESIDUAL;
            down->aux = (uint32_t)(n * w * 4);
            down->gpu = [h, a, n, w](Job&, void* st) {
                CK(cudaMemcpyAsync(h->df.hmind, h->df.taps + a * w, n * w * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
            };
            edge(after, down);
            Job* put = add_job(s, cpu, K_HEAD, -1);
            put->cpu = [h, tok, id, a, n](Job&, int) { g_mind.put(id, h->hm->pos + a, tok->data() + a, h->df.hmind, n); };
            edge(down, put);
            return;
        }
    }

    // the context of every row, after `after` and ups (every step: a sequence never loses drafting)
    template <class M>
    static Job* seed_job(Step* s, M* h, CpuLane* cpu, shared_ptr<vector<int>> tok, int T, int key, Job* after, const vector<Job*>& ups) {
        Job* seed = add_job(s, h->g, K_MTP, -1, 0);
        seed->gpu = [h, T, key](Job&, void* q) { h->run(key, T, (cudaStream_t)q, [=](cudaStream_t st) { h->df.seed(*h, T, st); }); };
        edge(after, seed);
        for (Job* f : ups)
            edge(f, seed);
        if (dump_file()) {
            Job* dj = add_job(s, cpu, K_HEAD, -1);
            dj->cpu = [h, tok, T](Job&, int) { h->df.dump_rows(h->g->device, *h->hm, tok->data(), T); };
            edge(seed, dj);
            seed = dj;
        }
        return seed;
    }

    // a block of drafts after each sampled segment's last kept token (drafting slots, up to NDM segments whose blocks stay
    // inside the context), after the sampling smp and the context seed; a segment's drafts are those, up to mtp_depth, whose
    // chances' product (Calib) is mtp_min_p or more
    template <class M> static void draft_jobs(Step* s, M* h, CpuLane* cpu, shared_ptr<vector<Seg>> segs, int key, Job* smp, Job* seed) {
        const vector<Seg>& sg = *segs;
        auto ds = make_shared<vector<int>>();
        const int nmax = std::min(NDM, step_rows / BS);   // (the logits hold step_rows rows)
        for (int i = 0; i < (int)sg.size(); i++)
            if (sg[i].sample && sg[i].sq->slot < h->n2 && sg[i].sq->mtp_ok && sg[i].p0 + (int)sg[i].tok.size() + BS < CTX && (int)ds->size() < nmax)
                ds->push_back(i);
        if (ds->empty())
            return;

        const int nd = (int)ds->size();
        Job* din = add_job(s, cpu, K_MTP, -1);
        din->cpu = [h, segs, ds, s](Job&, int) {
            s->mtp_t0 = now_ns();
            h->df.plan(h->tc.model.get("token_embd.weight"), *segs, *ds);
        };
        edge(smp, din);
        Job* dup = add_job(s, h->g, K_COPY, -1, 1);
        dup->what = C_MTP;
        dup->aux = (uint32_t)(sizeof(Meta) + (size_t)nd * BS * D * 4);
        dup->gpu = [h, nd](Job&, void* q) {
            const auto st = (cudaStream_t)q;
            Dflash& d = h->df;
            CK(cudaMemcpyAsync(d.md, d.hm, meta_bytes(*d.hm), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d.x, d.hx, (size_t)nd * BS * D * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d.did, d.hdid, NDM * 4, cudaMemcpyHostToDevice, st));
        };
        edge(din, dup);
        Job* dp = add_job(s, h->g, K_MTP, -1, 0);
        dp->gpu = [h, nd, key](Job&, void* q) { h->run(key + 1, nd * BS, (cudaStream_t)q, [=](cudaStream_t st) { h->df.pass(*h, nd, st); }); };
        edge(dup, dp);
        edge(seed, dp);
        seed->hold = 1, dp->hold = 2;
        Job* drafts = add_job(s, h->g, K_COPY, -1, 2);
        drafts->what = C_DRAFTS;
        drafts->gpu = [h](Job&, void* q) {
            CK(cudaMemcpyAsync(h->df.hdid, h->df.did, BS * NDM * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
            CK(cudaMemcpyAsync(h->df.hconf, h->df.conf, BS * NDM * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
        };
        edge(dp, drafts);
        Job* to_segs = add_job(s, cpu, K_MTP, -1);
        to_segs->cpu = [h, segs, ds, s](Job&, int) {
            Dflash& d = h->df;
            s->mtp_ns = now_ns() - s->mtp_t0;
            for (int g = 0; g < (int)ds->size(); g++) {
                Seg& sq = (*segs)[(*ds)[g]];
                auto& r = d.raw[sq.sq->slot];
                double stand = 1;
                sq.mdraft = -1;
                sq.mmore.clear();
                sq.mstand.clear();
                for (int i = 1; i < BS; i++)
                    r[i] = d.hconf[i * NDM + g];
                for (int i = 1; i <= mtp_depth && (stand *= d.cal.at(r[i])) >= mtp_min_p; i++) {
                    const int t = d.hdid[i * NDM + g];
                    if (i > 1)
                        sq.mmore.push_back(t);
                    else
                        sq.mdraft = t;
                    sq.mstand.push_back((float)stand);
                }
            }
            if (dump_file())
                d.dump_drafts((int)ds->size());
        };
        edge(drafts, to_segs);
    }
};

// One wave's view of one pipeline stage: layers l0 .. l1 - 1 on one GPU (the first stage also embeds, the last runs
// the head and the MTP layer). Workspace and staging are per wave; the sequence state (nslot slots) belongs to wave
// 0's Model, the other waves' Models share it.
template <class Sh> struct ModelT {
    using Model = ModelT;
    static constexpr int D = Sh::D, NB = Sh::NB, DR = Sh::DR, HR = Sh::HR, NL = Sh::NL, NE = Sh::NE, TOPK = Sh::TOPK, FF = Sh::FF;
    static constexpr int QKV = Sh::QKV, GV = Sh::GV, GD = Sh::GD, AH = Sh::AH, AKV = Sh::AKV, AD = Sh::AD, NV = Sh::NV, NG = Sh::NG;
    static constexpr int ED = Sh::ED;
    using ExpertCache = ExpertCacheT<NL, NE, FF, D>;

    // a layer's dense weights (the resident experts are in ExpertCache)
    struct Layer {
        Wt attn_hc[4], ffn_hc[4];   // GR read / inject of the mixer and of the FFN: [norm, down, up, inject]

        // GDN mixer
        Wt qkv;                 // q | k | v projection
        Wt gate;                // output gate (z)
        Wt beta, alpha;         // per v head: write strength, decay
        Wt conv;                // causal conv over q | k | v (kernel 4)
        Wt A, dtb;              // decay rate, its dt bias
        Wt ssm_norm, ssm_out;   // gated RMSNorm, output projection

        // attention mixer
        Wt q, k, v, o;         // projections (q rows carry the output gate)
        Wt q_norm, k_norm;     // per-head RMSNorms
        Wt iq, ik;             // the indexer's projections: q (IHEADS heads), k (one head)
        Wt iq_norm, ik_norm;   // and their RMSNorms

        // FFN: the router and the shared expert
        Wt router;
        Wt sh_gate, sh_up, sh_down;   // shared expert SwiGLU
        Edit mix_edit, ffn_edit;      // the abliteration's edits of the mixer's output and of the FFN's sum
        Wt sh_gate_inp;               // shared expert output gate

        // n-gram (Engram) branch, layer ple_layer only
        Wt ple_key, ple_value;        // key (per branch) and value projections
        Wt ple_norm_q, ple_norm_k;    // the gate's RMSNorms of the residual and the key
        Wt ple_norm_conv, ple_conv;   // the conv's input RMSNorm, the conv (kernel 4, dilation 3)
    };

    // the MTP layer: input projections, one attention and one MoE sublayer, the mixer ahead of the lm head. Its own
    // manifest's, or the model's nextn layer (fc_hidden is then eh_proj over both inputs, the experts' gate and up apart)
    struct MtpWeights {
        Wt fc_embd, fc_hidden;       // input projections: the next token's embedding, the residual (per branch)
        Wt norm_embd, norm_hidden;   // their RMSNorms
        Wt attn_hc[4], ffn_hc[4];    // GR read / inject of its attention and MoE sublayers
        Wt q, k, v, o;               // attention
        Wt q_norm, k_norm;
        Wt router;   // MoE: router, every expert's gate|up (nextn: gate, then up) and down rows, the shared expert
        Wt exp_gu, exp_up, exp_down;
        Wt sh_gate, sh_up, sh_down, sh_gate_inp;
        Wt mix[3];   // GR read of the mixer: [norm, down, up]
    };

    TensorCache& tc;
    GpuLane* g;            // this stage's GPU
    CpuLane* cpu;          // the CPU workers' shared queue (routing, sampling)
    ExpertCache* xc;       // resident expert slabs, the CPU experts' DRAM caches, routing counts
    int l0 = 0, l1 = NL;   // its layers: l0 .. l1 - 1
    int nslot = 1;         // sequence slots
    float* att_tmp = nullptr;
    float* idx_scores = nullptr;
    int npage = 32;   // KV pages in the pool

    // hyperparameters
    float eps = 1e-6f;   // RMSNorm epsilon
    float rope_base = 1e7f;
    int ple_layer = 1;           // the layer with the n-gram branch
    int pad = 0;                 // n-gram hash: the token before a sequence start (EOS)
    uint64_t mult[3];            // n-gram hash: multipliers of tokens t, t - 1, t - 2
    uint64_t off[NG], vsz[NG];   // n-gram hash heads: first table row, rows

    // dense weights
    Layer L[NL];
    Wt out_hc[3];   // GR read ahead of the head: [norm, down, up]
    Wt out;         // lm head

    // ---- device workspace (this wave's), rows of up to TMAX + 2 tokens
    // the residual and the GR (hyper-connection) read / write
    float* R;         // the residual: NB branches of D a token
    float* Rh;        // R normed per branch
    float* a;         // GR read: the down projection (HR a token)
    float* G;         // GR read: the branch gates (DR a token)
    float* x;         // the mixer's input
    float* xf;        // the FFN's input
    float *s1, *s2;   // GR inject weights of the mixer / the FFN (NB a token)
    float* y;         // a sublayer's output (D a token), into R by the GR write

    // GDN
    float* qkvb;      // q | k | v rows
    float* z;         // output gate
    float *bb, *aa;   // beta, alpha per v head
    float* yb;        // the delta rule's output per v head

    // attention
    float* qg;        // q | gate per head
    float* q;         // q normed and rotated
    float *kk, *vv;   // k (normed and rotated in place), v
    float* att;       // gated attention output
    float *qi, *ki;   // the indexer's q (IHEADS heads) and raw k a token
    int* sel;         // the blocks each query keeps (rt/ops.h ITOP a token)

    // FFN: routing, the shared expert, the resident experts
    float* lg;           // router logits
    int* ids;            // routed experts, TOPK a token
    float* wts;          // their weights
    int* pos;            // each assignment's row in the grouped GEMMs (-1: not resident)
    int* ng;             // resident expert groups (on the device: the count)
    int *gslot, *goff;   // per group: its slot, its first row
    int* tiles;          // cu_mma_tiles'
    int* rows;           // per grouped row: its token row
    int* nmiss;          // assignments not resident: the CPU's
    float *hg, *hu;      // shared expert gate / up rows (SwiGLU into hg)
    float* ys;           // shared expert output
    float* gs;           // shared expert gate logit, one a token
    float* gu;           // resident experts: gate | up rows
    float* hh;           // SwiGLU rows
    float* yd;           // down rows
    float* yg;           // the resident experts' weighted sum

    // n-gram branch
    float* e;         // n-gram embeddings (NG x ED a token); the MTP pass: the next tokens'
    float *pv, *pk;   // value (D a token) and key (DR a token) projections
    float *vt, *u;    // gated values, the conv's normed inputs (DR a token)

    // the head (last stage)
    float* Rg;   // the residual rows with logits
    float* logits = nullptr;

    Meta* md;      // the step's metadata
    CuAct act{};   // fbcu's quantized activations

    // ---- sequence state of nslot slots ([slot][layer][...]) and the KV pages ([layer][page][...]), wave 0's; strides
    // in elements
    void* S = nullptr;                   // GDN state, format sfmt
    float* ctail = nullptr;              // conv tails: the last 3 inputs
    float* phist = nullptr;              // n-gram conv history: the last 9 inputs
    void *Kc = nullptr, *Vc = nullptr;   // KV cache pages, format kvt
    float* Ic = nullptr;                 // the indexer's region of each page (rt/ops.h IPAGE floats a layer)
    int sfmt = 0;                        // GDN state format: 0 f32, 1 f16, 2 bf16
    int kvt = KV_F16;                    // KV cache format (ops.h KV_*)
    int n2 = 0;                          // slots with more than one recurrent-state buffer (those that may draft)
    int nbuf = std::max(mtp_depth, copy_depth) + 1;   // a chain slot's buffers: one more than the drafts a step (others: 2)
    int nc() const { return std::min(n2, mtp_chain); }   // the chain slots: the first drafting ones
    size_t sS = 0, sC = 0, sP = 0;       // per recurrent-state buffer: GDN state, conv tail, n-gram history
    size_t sKV = 0;                      // per page: one layer's K (or V) elements

    // ---- pinned host staging (mapped); hyr, the CPU experts' sum, is read by the combine directly
    float* hR;                  // the residual: the CPU's embedding, or the previous stage's
    float* he;                  // n-gram embeddings
    float* hxf;                 // the CPU experts' input rows
    float* hyr;                 // the CPU experts' sum
    float* hlogits = nullptr;   // logits (last stage)
    // sampling candidates (last stage, op_sample_cand): a superset of each logit row's best CAND_K, up to CCAP
    static constexpr int CAND_K = 256, CCAP = 2048;
    uint32_t *chist = nullptr, *csel = nullptr;
    float *cval = nullptr, *hcval = nullptr;
    int *cidx = nullptr, *ccnt = nullptr, *hcidx = nullptr, *hccnt = nullptr;
    float* hwts;                // routing of every layer, A2 entries each: weights, experts, rows
    int *hids, *hpos;
    bool stage = true;          // route() writes them and hxf for small steps (prepare_graphs: some expert is not resident)
    Meta* hm;   // the step's metadata
    Space* expert_space = nullptr;
    uint8_t *expert_up = nullptr, *expert_out = nullptr;
    int *expert_map = nullptr, *expert_full = nullptr;

    // ---- the MTP draft layer (last stage): weights, its KV cache (one attention layer, in the same pages), workspace,
    // staging
    bool has_mtp = false;
    bool nextn = false;   // the MTP layer is the model's nextn layer (blk.NL), not its own manifest
    MtpWeights mtp;
    void *Km = nullptr, *Vm = nullptr;   // its KV cache pages
    size_t sKm = 0;                      // per page: K (or V) elements
    float* Rm = nullptr;                 // its residual
    float* hn = nullptr;                 // its hidden input, RMS-normed (nextn: each branch's beside the embedding's)
    int* mrow = nullptr;                 // per MTP row: its row of R
    int* dids = nullptr;                 // the drafts
    float* amx = nullptr;                // the draft argmax's scratch
    int* dslot_all = nullptr;            // expert -> slot, the identity (every expert resident)
    Meta* mm = nullptr;                  // its metadata
    Meta* hmm = nullptr;                 // host staging of mm, mrow, dids and the embeddings
    int* hmrow = nullptr;
    int* hdids = nullptr;
    float* hme = nullptr;
    int mtp_rows = 0, mtp_drafts = 0;   // MTP rows and draft rows of the current step (set by its CPU job)
    int mtp_levels = 1;                 // and its chain's levels (1: no chain, no segment's would be verified)
    int mtp_key() const { return 65536 + (mtp_levels > 1) * 1024 + mtp_drafts; }   // its graph
    vector<int> dvoc;                   // the draft head's token subset (empty: the whole vocabulary)
    Wt dhead;                           // its rows of the lm head
    int* dvmap = nullptr;               // draft head row -> token
    // the MTP chain (depth > 1): each level runs the layer on the previous level's draft rows' residual (Rc) and their
    // drafts' embeddings (embT, the subset's rows in bf16, through einv) one position on (mc); levels whose positions a
    // sequence's pages do not hold run at position 0 of the trash page of the MTP KV cache
    int depth = mtp_depth;
    uint16_t* embT = nullptr;
    int* einv = nullptr;   // token -> its embT row (-1: not in the subset)
    int trash = -1;        // the MTP KV cache's page past npage
    float* Rc = nullptr;
    Meta *mc = nullptr, *hmc = nullptr;   // a Meta per level after the first, and its host staging
    float *dprob = nullptr, *hdprob = nullptr;   // the draft head's probability of each draft (dids' layout)

    // the DFlash2 drafter (dflash): the 35B's taps the mixer inputs, Flash Next's the residual ahead of the layer
    using Df = Dflash<std::conditional_t<std::is_same_v<Sh, A3B>, dfl::A3B, dfl::Flash>>;
    Df df;
    bool df_on() const { return dflash && l1 == NL; }   // this stage runs it

    // CUDA graphs of the GPU jobs for steps of up to graph_max tokens, built on first use per (job, T); kernel
    // arguments that change per step live in md, so a graph is valid for every later step. Used by the lane thread only.
    int graph_max = 16;
    GraphCache graphs;

    // the state's layout (rt/kvstore.h), per layer and slot
    static constexpr int NLAY = NL;
    static constexpr int SW = GV * GD * GD;            // GDN state elements
    static constexpr int CW = 3 * QKV;                 // conv tail floats
    static constexpr int KVW = AKV * AD;               // K (or V) elements a token
    static constexpr size_t PB = (size_t)9 * DR * 4;   // n-gram history bytes (one layer)
    static constexpr int ER = 16;                      // embedding and n-gram rows per work item
    static constexpr size_t A2 = (TMAX + 2) * TOPK;    // routing entries per layer in hids / hwts / hpos
    static constexpr int HOST_T = 16;                  // steps up to this long stage the CPU leg's input in route()
    static constexpr int RC = 8;                       // the CPU sum in RC column chunks, so several workers share it

    ModelT(TensorCache& t, GpuLane* gl, CpuLane* c, ExpertCache* x_, int a_, int b_, int ns)
        : tc(t), g(gl), cpu(c), xc(x_), l0(a_), l1(b_), nslot(ns),
          nextn(t.model.find("blk." + to_string(NL) + ".nextn.eh_proj.weight") != nullptr) {}

    static int gdn_before(int l) { return l - l / 4; }   // GDN layers below layer l
    static int att_before(int l) { return l / 4; }       // attention layers below layer l
    int sbytes() const { return sfmt ? 2 : 4; }          // bytes of a GDN state element

    // ---- setup

    // a dense weight: its device copy (or the host's)
    Wt w(const string& name) {
        const Tensor& t = tc.model.get(name);
        const TEntry* e = tc.find(name);
        return { e ? e->ptr : t.data, t.type, t.nb1(), (int)t.ne[0], (int)t.ne[1] };
    }

    // n rows of a weight from row r0: a fused tensor's part
    static Wt part(Wt t, int r0, int n) {
        t.p += (size_t)r0 * t.ld;
        t.N = n;
        return t;
    }

    // device buffers from a space: dv(floats, label)
    static auto space_dv(Space* sp) {
        return [sp](size_t n, const char* label) {
            float* p = (float*)sp->alloc(n * 4, label);
            if (!p) {
                fprintf(stderr, "%s: out of space for %s\n", sp->name.c_str(), label);
                exit(1);
            }

            return p;
        };
    }

    // workspace from vram; the sequence state (KV cache included) from sspace, or shared with wave 0's Model
    void init(Space* vram, Space* sspace, Space* pinned, const Model* share) {
        auto& m = tc.model;
        eps = (float)m.hpf("qwen4exp.attention.layer_norm_rms_epsilon");
        rope_base = (float)m.hpf("qwen4exp.rope.freq_base");
        ple_layer = (int)m.hpi("qwen4exp.ple.layers");
        pad = (int)m.hpi("qwen4exp.ple.eos_token_id");
        for (int i = 0; i < 3; i++)
            mult[i] = (uint64_t)m.hpi("qwen4exp.ple.layer_multipliers", i);
        for (int i = 0; i < NG; i++) {
            off[i] = (uint64_t)m.hpi("qwen4exp.ple.head_offsets", i);
            vsz[i] = (uint64_t)m.hpi("qwen4exp.ple.head_vocab_sizes", i);
        }

        // the dense weights
        auto hc = [&](Wt* h, const string& p, bool inj) {   // a GR read: [norm, down, up], and [inject]
            h[0] = w(p + "norm.weight");
            h[2] = w(p + "up.weight");
            if (tc.model.find(p + "down_inject.weight")) {   // down | inject in one tensor (llama.cpp's)
                const Wt di = w(p + "down_inject.weight");
                h[1] = part(di, 0, HR);
                h[3] = part(di, HR, NB);
                return;
            }

            h[1] = w(p + "down.weight");
            if (inj)
                h[3] = w(p + "inject.weight");
        };

        for (int l = 0; l < NL; l++) {
            const string b = "blk." + to_string(l) + ".";
            Layer& lw = L[l];
            hc(lw.attn_hc, b + "hc_attn_", true);
            hc(lw.ffn_hc, b + "hc_ffn_", true);
            if (l % 4 == 3) {
                lw.q = w(b + "attn_q.weight");
                lw.k = w(b + "attn_k.weight");
                lw.v = w(b + "attn_v.weight");
                lw.q_norm = w(b + "attn_q_norm.weight");
                lw.k_norm = w(b + "attn_k_norm.weight");
                lw.o = w(b + "attn_output.weight");
                lw.iq = w(b + "indexer.q_proj.weight");
                lw.ik = w(b + "indexer.k_proj.weight");
                lw.iq_norm = w(b + "indexer.q_norm.weight");
                lw.ik_norm = w(b + "indexer.k_norm.weight");
            } else {
                if (tc.model.find(b + "attn_qkv_gate.weight")) {   // qkv | z and beta | alpha in one tensor each (llama.cpp's)
                    const Wt qz = w(b + "attn_qkv_gate.weight"), ba = w(b + "ssm_beta_alpha.weight");
                    lw.qkv = part(qz, 0, QKV);
                    lw.gate = part(qz, QKV, GV * GD);
                    lw.beta = part(ba, 0, GV);
                    lw.alpha = part(ba, GV, GV);
                } else {
                    lw.qkv = w(b + "attn_qkv.weight");
                    lw.gate = w(b + "attn_gate.weight");
                    lw.beta = w(b + "ssm_beta.weight");
                    lw.alpha = w(b + "ssm_alpha.weight");
                }
                lw.conv = w(b + "ssm_conv1d.weight");
                lw.A = w(b + "ssm_a");
                lw.dtb = w(b + "ssm_dt.bias");
                lw.ssm_norm = w(b + "ssm_norm.weight");
                lw.ssm_out = w(b + "ssm_out.weight");
            }

            lw.router = w(b + "ffn_gate_inp.weight");
            lw.sh_gate = w(b + "ffn_gate_shexp.weight");
            lw.sh_up = w(b + "ffn_up_shexp.weight");
            lw.sh_down = w(b + "ffn_down_shexp.weight");
            lw.mix_edit = tc.edit(l, "attn");
            lw.ffn_edit = tc.edit(l, "ffn");
            lw.sh_gate_inp = w(b + "ffn_gate_inp_shexp.weight");
            if (l == ple_layer) {
                lw.ple_key = w(b + "ple_key.weight");
                lw.ple_value = w(b + "ple_value.weight");
                lw.ple_norm_q = w(b + "ple_norm_query.weight");
                lw.ple_norm_k = w(b + "ple_norm_key.weight");
                lw.ple_norm_conv = w(b + "ple_norm_conv.weight");
                lw.ple_conv = w(b + "ple_conv1d.weight");
            }
        }

        hc(out_hc, "output_hc_", false);
        out = w("output.weight");

        if (dflash)
            df.init(*this, l1 == NL);

        // the MTP layer's weights: its own manifest, joined to the model's, or the model's nextn layer
        has_mtp = l1 == NL && (nextn || tc.model.find("mtp.fc_embedding.weight")) && has_mtp;
        if (has_mtp && nextn) {
            const string b = "blk." + to_string(NL) + ".";
            mtp.fc_hidden = w(b + "nextn.eh_proj.weight");
            mtp.norm_embd = w(b + "nextn.enorm.weight");
            mtp.norm_hidden = w(b + "nextn.hnorm.weight");
            hc(mtp.mix, b + "nextn.hc_head_", false);
            hc(mtp.attn_hc, b + "hc_attn_", true);
            hc(mtp.ffn_hc, b + "hc_ffn_", true);
            mtp.q = w(b + "attn_q.weight");
            mtp.k = w(b + "attn_k.weight");
            mtp.v = w(b + "attn_v.weight");
            mtp.o = w(b + "attn_output.weight");
            mtp.q_norm = w(b + "attn_q_norm.weight");
            mtp.k_norm = w(b + "attn_k_norm.weight");
            mtp.router = w(b + "ffn_gate_inp.weight");
            mtp.sh_gate = w(b + "ffn_gate_shexp.weight");
            mtp.sh_up = w(b + "ffn_up_shexp.weight");
            mtp.sh_down = w(b + "ffn_down_shexp.weight");
            mtp.sh_gate_inp = w(b + "ffn_gate_inp_shexp.weight");
            mtp.exp_gu = w(b + "ffn_gate_exps.weight");
            mtp.exp_up = w(b + "ffn_up_exps.weight");
            mtp.exp_down = w(b + "ffn_down_exps.weight");
        } else if (has_mtp) {
            auto mw = [&](const string& n) { return w("mtp." + n); };
            auto mhc = [&](Wt* h, const string& p, bool inj) {
                h[0] = mw(p + "hc_norm.weight");
                h[1] = mw(p + "input_mix_weight_down.weight");
                h[2] = mw(p + "input_mix_weight_up.weight");
                if (inj)
                    h[3] = mw(p + "block_inject_weight.weight");
            };

            mtp.fc_embd = mw("fc_embedding.weight");
            mtp.fc_hidden = mw("fc_hidden.weight");
            mtp.norm_embd = mw("pre_fc_norm_embedding.weight");
            mtp.norm_hidden = mw("pre_fc_norm_hidden.weight");
            mhc(mtp.mix, "hyper_connection_mixer.", false);
            mhc(mtp.attn_hc, "layers.0.attn_hyper_connection.", true);
            mhc(mtp.ffn_hc, "layers.0.mlp_hyper_connection.", true);
            mtp.q = mw("layers.0.self_attn.q_proj.weight");
            mtp.k = mw("layers.0.self_attn.k_proj.weight");
            mtp.v = mw("layers.0.self_attn.v_proj.weight");
            mtp.o = mw("layers.0.self_attn.o_proj.weight");
            mtp.q_norm = mw("layers.0.self_attn.q_norm.weight");
            mtp.k_norm = mw("layers.0.self_attn.k_norm.weight");
            mtp.router = mw("layers.0.mlp.gate.weight");
            mtp.sh_gate = mw("layers.0.mlp.shared_expert.gate_proj.weight");
            mtp.sh_up = mw("layers.0.mlp.shared_expert.up_proj.weight");
            mtp.sh_down = mw("layers.0.mlp.shared_expert.down_proj.weight");
            mtp.sh_gate_inp = mw("layers.0.mlp.shared_expert_gate.weight");
            mtp.exp_gu = mw("layers.0.mlp.experts.gate_up_proj");
            mtp.exp_down = mw("layers.0.mlp.experts.down_proj");
        }

        // device buffers
        buffers(space_dv(vram));
        if (share)
            share_state(*share);
        else
            state_buffers(space_dv(sspace));

        // pinned staging
        const size_t T2 = TMAX + 2;
        auto hp = [&](size_t n, const char* label) {   // n floats
            float* p = (float*)pinned->alloc(n * 4, label);
            if (!p) {
                fprintf(stderr, "pinned space full\n");
                exit(1);
            }

            return p;
        };

        hR = hp(T2 * DR, "staging: hR");
        he = hp(T2 * D, "staging: he");
        hxf = hp(T2 * D, "staging: hxf");
        hyr = hp(T2 * D, "staging: hyr");
        if (l1 == NL) {
            hlogits = hp((LMAX + 2) * (size_t)NV, "staging: hlogits");
            hcval = hp(LMAX * CCAP, "staging: sampling candidates");
            hcidx = (int*)hp(LMAX * CCAP, "staging: sampling candidates");
            hccnt = (int*)hp(LMAX, "staging: sampling candidates");
        }
        hwts = hp(A2 * NL, "staging: hwts");
        hids = (int*)hp(A2 * NL, "staging: hids");
        hpos = (int*)hp(A2 * NL, "staging: hpos");
        hm = (Meta*)hp(sizeof(Meta) / 4, "staging: hm");

        // the MTP pass's staging, and its slot map: every expert resident, slot e holds expert e
        if (has_mtp) {
            hmm = (Meta*)hp(sizeof(Meta) / 4, "staging: hmm");
            hmrow = (int*)hp(T2, "staging: hmrow");
            hdids = (int*)hp(LMAX * depth, "staging: hdids");
            hme = hp(T2 * D, "staging: hme");
            if (depth > 1) {
                hdprob = hp(LMAX * depth, "staging: hdprob");
                hmc = (Meta*)hp(sizeof(Meta) / 4 * (depth - 1), "staging: hmc");
            }
            vector<int> id(NE);
            for (int i = 0; i < NE; i++)
                id[i] = i;
            CK(cudaMemcpy(dslot_all, id.data(), NE * 4, cudaMemcpyHostToDevice));
        }

        if (df_on())
            df.staging(hp, l0 == 0);
    }

    // the state's strides
    void sizes() {
        const size_t ngdn = gdn_before(l1) - gdn_before(l0);
        sS = ngdn * GV * GD * GD;
        sC = ngdn * 3 * QKV;
        sKV = (size_t)KP * AKV * AD;
        sP = l0 <= ple_layer && ple_layer < l1 ? (size_t)9 * DR : 0;
    }

    // the sequence state of nslot slots, n2 of them with 2 recurrent-state buffers or (chain slots) nbuf, and npage KV
    // pages; dv(floats, label) allocates
    template <class F> void state_buffers(F dv) {
        sizes();
        const size_t nb = sbuf_first(nslot, n2, nc(), nbuf);   // recurrent-state buffers
        const size_t na = att_before(l1) - att_before(l0);   // attention layers
        S = dv(sS * nb * sbytes() / 4, "GDN recurrent state");
        ctail = dv(sC * nb, "Convolution tails");
        Kc = dv(na * npage * sKV * kv_bytes(kvt) / 4, "KV cache: keys");
        Vc = dv(na * npage * sKV * kv_bytes(kvt) / 4, "KV cache: values");
        Ic = dv(na * npage * IPAGE, "QSA indexer cache");
        phist = dv(sP * nb, "N-gram recurrent history");
        sKm = has_mtp ? (size_t)KP * AKV * AD : 0;
        if (has_mtp) {
            const size_t np = npage + (depth > 1);   // and the chain's trash page
            Km = dv(np * sKm * kv_bytes(kvt) / 4, "MTP KV keys");
            Vm = dv(np * sKm * kv_bytes(kvt) / 4, "MTP KV values");
            trash = depth > 1 ? npage : -1;
        }

        if (has_mtp && depth > 1) {   // the chain's draft embeddings: the subset's rows of token_embd in bf16
            embT = (uint16_t*)dv((dvoc.size() * D + 1) / 2, "MTP chain embeddings");
            einv = (int*)dv(NV, "MTP chain embeddings");
            if (einv) {   // not state_bytes' sizing
                const Tensor& te = tc.model.get("token_embd.weight");
                vector<int> inv(NV, -1);
                vector<uint16_t> tab(dvoc.size() * D);
                vector<float> row(D);
                for (size_t i = 0; i < dvoc.size(); i++) {
                    inv[dvoc[i]] = (int)i;
                    deq(te.type, te.row(dvoc[i]), D, row.data());
                    for (int k = 0; k < D; k++) {   // round to nearest even
                        uint32_t u;
                        memcpy(&u, &row[k], 4);
                        tab[i * D + k] = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
                    }
                }

                CK(cudaMemcpy(embT, tab.data(), tab.size() * 2, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(einv, inv.data(), (size_t)NV * 4, cudaMemcpyHostToDevice));
            }
        }

        if (has_mtp && !dvoc.empty()) {   // the draft head, once for all waves: the subset's rows of the lm head, from its file
            const fbr::Tensor& o = tc.model.get("output.weight");
            const int k = (int)o.ne[0];
            const size_t ld = mtp_head_q4 ? (size_t)k / 32 * 18 : o.nb1();   // mtp_head_q4: a Q4_0 copy
            dhead.p = (const uint8_t*)dv((dvoc.size() * ld + 16 + 3) / 4, "MTP draft head");
            dvmap = (int*)dv(dvoc.size(), "MTP draft head");
            if (dvmap) {   // not state_bytes' sizing
                auto sub = TensorCache::gather(o, dvoc);
                if (mtp_head_q4) {
                    vector<uint8_t> q;
                    requant(o.type, sub.data(), o.nb1(), (int)dvoc.size(), k, fb::T_Q4_0, q);
                    sub.swap(q);
                }
                CK(cudaMemcpy((void*)dhead.p, sub.data(), std::min(sub.size(), dvoc.size() * ld + 16), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dvmap, dvoc.data(), dvoc.size() * 4, cudaMemcpyHostToDevice));
            }
            dhead.type = mtp_head_q4 ? fb::T_Q4_0 : o.type;
            dhead.ld = ld;
            dhead.K = k;
            dhead.N = (int)dvoc.size();
        }

        if (df_on())
            df.state_buffers(dv, n2);

        if (has_mtp && mtp_q8 && !nextn) {   // its manifest's bf16 matrices as Q8_0 copies, from its file (K = 320: none, cu_quant)
            const pair<Wt*, const char*> ws[] = {
                { &mtp.fc_embd, "fc_embedding.weight" },
                { &mtp.fc_hidden, "fc_hidden.weight" },
                { &mtp.q, "layers.0.self_attn.q_proj.weight" },
                { &mtp.k, "layers.0.self_attn.k_proj.weight" },
                { &mtp.v, "layers.0.self_attn.v_proj.weight" },
                { &mtp.o, "layers.0.self_attn.o_proj.weight" },
                { &mtp.attn_hc[1], "layers.0.attn_hyper_connection.input_mix_weight_down.weight" },
                { &mtp.ffn_hc[1], "layers.0.mlp_hyper_connection.input_mix_weight_down.weight" },
                { &mtp.mix[1], "hyper_connection_mixer.input_mix_weight_down.weight" },
                { &mtp.router, "layers.0.mlp.gate.weight" },
                { &mtp.sh_gate, "layers.0.mlp.shared_expert.gate_proj.weight" },
                { &mtp.sh_up, "layers.0.mlp.shared_expert.up_proj.weight" },
                { &mtp.sh_down, "layers.0.mlp.shared_expert.down_proj.weight" },
            };
            for (auto [wt, name] : ws) {
                const Tensor& t = tc.model.get(string("mtp.") + name);
                const int k = (int)t.ne[0], n = (int)t.ne[1];
                if (t.type != fb::T_BF16 || k % 32)
                    continue;
                const size_t ld = (size_t)k / 32 * 34;
                uint8_t* p = (uint8_t*)dv(((size_t)n * ld + 16 + 3) / 4, "MTP layer (Q8_0)");
                if (p) {   // not state_bytes' sizing
                    vector<int> rows(n);
                    for (int r = 0; r < n; r++)
                        rows[r] = r;
                    vector<uint8_t> q;
                    requant(t.type, TensorCache::gather(t, rows).data(), t.nb1(), n, k, fb::T_Q8_0, q);
                    CK(cudaMemcpy(p, q.data(), q.size(), cudaMemcpyHostToDevice));
                    *wt = { p, fb::T_Q8_0, ld, k, n };
                }
            }
        }
    }

    // wave 0's sequence state
    void share_state(const Model& w0) {
        sizes();
        nslot = w0.nslot;
        npage = w0.npage;
        kvt = w0.kvt;
        sfmt = w0.sfmt;
        n2 = w0.n2;
        nbuf = w0.nbuf;
        S = w0.S;
        ctail = w0.ctail;
        Kc = w0.Kc;
        Vc = w0.Vc;
        Ic = w0.Ic;
        phist = w0.phist;
        Km = w0.Km;
        Vm = w0.Vm;
        sKm = w0.sKm;
        dhead = w0.dhead;
        dvmap = w0.dvmap;
        if (has_mtp)
            mtp = w0.mtp;   // its weights, with wave 0's Q8_0 copies (mtp_q8)
        embT = w0.embT;
        einv = w0.einv;
        trash = w0.trash;
        df.ring = w0.df.ring;
    }

    // what state_buffers allocates (with each allocation's alignment), and 1 MiB
    size_t state_bytes() {
        size_t n = 0;
        state_buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (1u << 20);
    }

    // the workspace of this stage; dv(floats, label) returns a device buffer
    template <class F> void buffers(F dv) {
        const size_t T2 = TMAX + 2;
        R = dv(T2 * DR, "workspace: R");
        Rh = dv(T2 * DR, "workspace: Rh");
        a = dv(T2 * HR, "workspace: a");
        G = dv(T2 * DR, "workspace: G");
        x = dv(T2 * D, "workspace: x");
        s1 = dv(T2 * NB, "workspace: s1");
        s2 = dv(T2 * NB, "workspace: s2");
        y = dv(T2 * D, "workspace: y");
        qkvb = dv(T2 * QKV, "workspace: qkvb");
        z = dv(T2 * GV * GD, "workspace: z");
        bb = dv(T2 * GV, "workspace: bb");
        aa = dv(T2 * GV, "workspace: aa");
        yb = dv(T2 * GV * GD, "workspace: yb");
        qg = dv(T2 * AH * AD * 2, "workspace: qg");
        kk = dv(T2 * AKV * AD, "workspace: kk");
        vv = dv(T2 * AKV * AD, "workspace: vv");
        q = dv(T2 * AH * AD, "workspace: q");
        att = dv(T2 * AH * AD, "workspace: att");
        att_tmp = dv((size_t)T2 * 8 * AH * (AD + 2), "Attention scratch");
        qi = dv(T2 * IHEADS * IDIM, "workspace: qi");
        ki = dv(T2 * IDIM, "workspace: ki");
        sel = (int*)dv(T2 * ITOP, "workspace: sel");
        idx_scores = dv(T2 * idx_stride(CTX), "QSA scores");
        lg = dv(T2 * NE, "workspace: lg");
        xf = dv(T2 * D, "workspace: xf");
        hg = dv(T2 * FF, "workspace: hg");
        hu = dv(T2 * FF, "workspace: hu");
        ys = dv(T2 * D, "workspace: ys");
        gs = dv(T2, "workspace: gs");
        e = dv(T2 * D, "workspace: e");
        pv = dv(T2 * D, "workspace: pv");
        pk = dv(T2 * DR, "workspace: pk");
        vt = dv(T2 * DR, "workspace: vt");
        u = dv(T2 * DR, "workspace: u");
        if (l1 == NL) {
            logits = dv((LMAX + 2) * (size_t)NV, "Logits");
            Rg = dv(LMAX * (size_t)DR, "workspace: Rg");
            chist = (uint32_t*)dv(LMAX * CAND_BINS, "Sampling candidates");
            csel = (uint32_t*)dv(LMAX * 3, "Sampling candidates");
            cval = dv(LMAX * CCAP, "Sampling candidates");
            cidx = (int*)dv(LMAX * CCAP, "Sampling candidates");
            ccnt = (int*)dv(LMAX, "Sampling candidates");
            if (chist) {   // zero once: the kernels leave it zero
                int d0 = 0;
                CK(cudaGetDevice(&d0));
                CK(cudaSetDevice(g->device));
                CK(cudaMemset(chist, 0, (size_t)LMAX * CAND_BINS * 4));
                CK(cudaSetDevice(d0));
            }
        }

        // the widest activations a token (nextn: eh_proj's; DFlash2: its taps')
        const size_t aw = std::max({ QKV, (has_mtp && nextn ? 2 : 1) * DR, df_on() ? dfl::NT * D : 0 });
        act.q = (int8_t*)dv(T2 * aw / 4, "workspace: act.q");
        act.s = dv(T2 * aw / 32, "workspace: act.s");
        act.m = dv(T2 * aw / 16, "workspace: act.m");
        wts = dv(A2, "workspace: wts");
        gu = dv(A2 * 2 * FF, "Expert gate/up rows");
        hh = dv(A2 * FF, "Expert hidden rows");
        yd = dv(A2 * D, "Expert output rows");
        yg = dv(T2 * D, "workspace: yg");
        ids = (int*)dv(A2, "workspace: ids");
        pos = (int*)dv(A2, "workspace: pos");
        rows = (int*)dv(A2, "workspace: rows");
        ng = (int*)dv(1, "workspace: ng");
        gslot = (int*)dv(NE, "workspace: gslot");
        goff = (int*)dv(NE + 1, "workspace: goff");
        tiles = (int*)dv(2 + NE + T2 * TOPK / 8, "workspace: tiles");
        nmiss = (int*)dv(1, "workspace: nmiss");
        md = (Meta*)dv(sizeof(Meta) / 4, "workspace: md");
        if (dflash)
            df.buffers(dv, l1 == NL);
        if (has_mtp) {
            Rm = dv(T2 * DR, "MTP workspace: Rm");
            hn = dv(T2 * DR * (nextn ? 2 : 1), "MTP workspace: hn");
            mrow = (int*)dv(T2, "MTP workspace: mrow");
            dids = (int*)dv(LMAX * depth, "MTP workspace: dids");
            amx = dv(LMAX * ARGMAX_SCRATCH, "MTP workspace: amx");
            dslot_all = (int*)dv(NE, "MTP workspace: dslot_all");
            mm = (Meta*)dv(sizeof(Meta) / 4, "MTP workspace: mm");
            if (depth > 1) {
                Rc = dv(LMAX * DR, "MTP workspace: Rc");
                dprob = dv(LMAX * depth, "MTP workspace: dprob");
                mc = (Meta*)dv(sizeof(Meta) / 4 * (depth - 1), "MTP workspace: mc");
            }
        }
    }

    // what buffers allocates (with each allocation's alignment), and 16 MiB
    size_t vram_bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (16u << 20);
    }

    // the pinned staging of one stage (last: the last stage, with the logits and the MTP pass's)
    static size_t pinned_bytes(bool last) {
        const size_t T2 = TMAX + 2;
        const size_t head = last ? (LMAX + 2) * (size_t)NV + T2 * (D + 1) + 2 * LMAX * mtp_depth + LMAX * (2 * CCAP + 1) : 0;
        return (T2 * (DR + D * 3 + 3 * TOPK * NL) + head) * 4 + (last ? mtp_depth + 1 : 2) * sizeof(Meta) + (4u << 20) +
               (dflash ? Df::pinned_bytes(last) : 0);
    }

    // zero a slot's recurrent state, every buffer of a drafting slot (the KV cache needs no reset: attention reads
    // only positions written before)
    void reset(int slot, cudaStream_t st) {
        const size_t b = sbuf_first(slot, n2, nc(), nbuf);   // its first buffer
        const size_t n = sbuf_count(slot, n2, nc(), nbuf);
        CK(cudaMemsetAsync((uint8_t*)S + b * sS * sbytes(), 0, n * sS * sbytes(), st));
        CK(cudaMemsetAsync(ctail + b * sC, 0, n * sC * 4, st));
        if (sP)
            CK(cudaMemsetAsync(phist + b * sP, 0, n * sP * 4, st));
    }

    // ---- CUDA graphs

    void clear_graphs() { graphs.clear(); }

    // f on stream st: a prepared graph of (key, T) when T <= graph_max
    void run(int key, int T, cudaStream_t st, const function<void(cudaStream_t)>& f) {
        const int group = key >= 65536 ? 65536 : key % 1024;
        if (T > graph_max) {
            f(st);
            return;
        }

        graphs.run((uint64_t)key << 16 | T, st, f, group);
    }

    // route() stages the CPU leg's input of T tokens (in every layer, so the graphs hold whatever residency comes)
    bool staged(int T) const { return stage && T <= HOST_T; }

    void prepare_graphs(int T, cudaStream_t st) {
        graphs.preparing = true;
        stage = false;
        for (int l = l0; l < l1; l++)
            stage |= (int)xc->L[l].ex.size() < NE;
        for (int l = l0; l < l1; l++) {
            run(l * 8, T, st, [&](cudaStream_t q) { mixer(l, T, q); });
            run(l * 8 + 1, T, st, [&](cudaStream_t q) { route(l, T, q, staged(T)); });
            run(l * 8 + 3, T, st, [&](cudaStream_t q) { combine(l, T, q); });
            if (!xc->L[l].ex.empty())
                run(l * 8 + 2, T, st, [&](cudaStream_t q) { moe(l, T, q); });
            if (l == ple_layer)
                run(l * 8 + 4, T, st, [&](cudaStream_t q) { engram(l, T, q); });
            if (xc->uploads(l, l + 1))
                run(l * 8 + 5, T, st, [&](cudaStream_t q) {
                    op_moe_plan<Sh>(ids, xc->L[l].dslot, T, ng, gslot, goff, rows, pos, nmiss, q);
                    moe(l, T, q, y);
                    op_add(yg, y, (size_t)T * D, q);
                });
        }

        if (l1 == NL && T <= LMAX) {
            run(NL * 8, T, st, [&](cudaStream_t q) { head(T, q); });
            run(NL * 8 + 6, T, st, [&](cudaStream_t q) { head_cand(T, q); });
        }
        if (l1 == NL && df_on())
            df.prepare_graphs(*this, T, NL * 8 + 1, st);
        if (l1 == NL && has_mtp) {
            mtp_rows = T;
            for (mtp_levels = depth; mtp_levels >= 1; mtp_levels = mtp_levels > 1 ? 1 : 0)   // with the chain, without
                for (mtp_drafts = std::min({ T, n2, mtp_levels > 1 ? mtp_chain : LMAX }); mtp_drafts >= (mtp_levels > 1 ? 1 : 0);
                     mtp_drafts--)
                    run(mtp_key(), T, st, [&](cudaStream_t q) { mtp_layer(q); });
        }

        mtp_rows = mtp_drafts = 0;
        mtp_levels = 1;
        graphs.preparing = false;
    }

    // ---- GPU pieces (on the lane's compute stream)

    static bool fl(const Wt& w) { return w.type == fb::T_F32 || w.type == fb::T_F16 || w.type == fb::T_BF16; }

    // Y[M][N] = X[M][K] W^T: float weights by op_gemvf, quantized ones by fbcu
    // prev: the gemm just before over the same X; when it quantized X to this weight's activation format, X is not
    // quantized again
    void gemm(const Wt& wt, const float* X, float* Y, int M, cudaStream_t st, const Wt* prev = nullptr) {
        if (wt.type == fb::T_BF16 && op_gemvb(wt.p, wt.N, Y, nullptr, 0, nullptr, X, M, wt.K, st))
            return;
        if (fl(wt)) {
            const int ft = wt.type == fb::T_F32 ? 0 : wt.type == fb::T_F16 ? 1 : 2;
            op_gemvf(wt.p, ft, X, Y, M, wt.N, wt.K, st);
            return;
        }

        const int Mp = M == 1 && wt.K % 256 == 0 ? 1 : wt.K % 128 ? (M + 3) & ~3 : (M + 1) & ~1;   // cu_quant: M K % 256 == 0 (K 320)
        if (!prev || fl(*prev) || prev->K != wt.K || cu_act(prev->type) != cu_act(wt.type))
            cu_quant(wt.type, X, Mp, wt.K, act);

        // GEMV passes of 8 rows up to 16 rows (32 for narrow outputs) unless the output is wide: the MMA's tiles have too
        // few blocks for narrow outputs, and wide ones (the head) would be read once per pass
        // (kbench --graph, T = 16: ssm_out 99 -> 26 us, shared expert 90 -> 37 us)
        const bool gemv = Mp <= 8 || (Mp <= 16 && wt.N <= 16384) || (Mp <= 32 && wt.N <= 4096);
        cu_gemm(wt.type, wt.p, wt.ld, act, Y, Mp, wt.N, wt.K, gemv ? CU_GEMV : CU_MMA);
    }

    // two bf16 weights over the same input in one launch at decode sizes, else one after the other
    void gemm2(const Wt& w1, float* Y1, const Wt& w2, float* Y2, const float* X, int M, cudaStream_t st, const Wt* prev = nullptr) {
        if (w1.type == fb::T_BF16 && w2.type == fb::T_BF16 && w1.K == w2.K && op_gemvb(w1.p, w1.N, Y1, w2.p, w2.N, Y2, X, M, w1.K, st))
            return;
        gemm(w1, X, Y1, M, st, prev);
        gemm(w2, X, Y2, M, st, &w1);
    }

    // GR read of Rin's T rows with weights h: xo = the branches' gated mix; so (if not null) = the inject weights
    void gr_read(const Wt* h, const float* Rin, int T, float* xo, float* so, cudaStream_t st) {
        if constexpr (HR == 256 && NB == 4 && D % 1024 == 0)
            if (T <= 16 && h[1].type == fb::T_Q8_0 && (!so || h[3].type == fb::T_Q8_0)) {
                op_gr_down<Sh>(Rin, (const float*)h[0].p, h[1].p, so ? h[3].p : nullptr, eps, Rh, act.q, act.s, a, so, T, st);
                if (h[2].type == fb::T_Q8_0) {
                    op_gr_up<Sh>(h[2].p, a, Rh, xo, T, st);
                } else {
                    gemm(h[2], a, G, T, st);
                    op_gr_mix<Sh>(G, Rh, xo, T, st);
                }
                return;
            }
        op_rms(Rin, D, Rh, D, (const float*)h[0].p, NB, T * NB, D, eps, st);
        // the down projection with its SiLU in one launch where both are bf16 (and its inject weights beside it)
        const bool bf = h[1].type == fb::T_BF16 && (!so || (h[3].type == fb::T_BF16 && h[3].K == h[1].K));
        if (!bf || !op_gemvb(h[1].p, h[1].N, a, so ? h[3].p : nullptr, so ? h[3].N : 0, so, Rh, T, h[1].K, st, 1.0f / NB)) {
            if (so)
                gemm2(h[1], a, h[3], so, Rh, T, st);
            else
                gemm(h[1], Rh, a, T, st);
            op_silu_scale(a, (size_t)T * HR, 1.0f / NB, st);
        }
        gemm(h[2], a, G, T, st);
        op_gr_mix<Sh>(G, Rh, xo, T, st, so);
    }

    // layer l's mixer between its GR read and write: GDN, or attention every 4th layer
    // (of its graph branches, and route's, at most one writes act and one calls op_gemvf, whose partial sums share a buffer)
    void mixer(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        gr_read(lw.attn_hc, R, T, x, s1, st);
        if (dflash)
            df.tap(Df::TB > 1 ? R : x, l, T, st);
        if (l % 4 == 3) {
            const int ai = l / 4 - att_before(l0);   // this stage's attention layer
            // graph branches: the queries, the KV rows, the indexer
            const int qa = cu_act(lw.q.type);
            const bool fork = qa >= 0 && cu_act(lw.k.type) == qa && cu_act(lw.v.type) == qa && fl(lw.iq) && fl(lw.ik);
            if (fork) {
                cu_quant(lw.q.type, x, T, D, act);
                cu_mark(CU_FORK);
            }
            gemm(lw.q, x, qg, T, st, fork ? &lw.q : nullptr);
            op_rms(qg, 2 * AD, q, AD, (const float*)lw.q_norm.p, 1, T * AH, AD, eps, st);
            op_rope(q, T * AH, AD, AH, 64, rope_base, md, st);
            if (fork)
                cu_mark(CU_BRANCH);
            gemm(lw.k, x, kk, T, st, &lw.q);
            gemm(lw.v, x, vv, T, st, &lw.k);
            op_rms(kk, AD, kk, AD, (const float*)lw.k_norm.p, 1, T * AKV, AD, eps, st);
            op_rope(kk, T * AKV, AD, AKV, 64, rope_base, md, st);
            const size_t ko = (size_t)ai * npage * sKV * kv_bytes(kvt);
            void* Kl = (uint8_t*)Kc + ko;
            void* Vl = (uint8_t*)Vc + ko;
            op_kv_append(kk, vv, Kl, Vl, sKV, kvt, AKV, T, md, st);
            if (fork)
                cu_mark(CU_BRANCH);
            gemm2(lw.iq, qi, lw.ik, ki, x, T, st);   // the indexer: its keys into the pages, the blocks each query keeps
            op_rms(qi, IDIM, qi, IDIM, (const float*)lw.iq_norm.p, 1, T * IHEADS, IDIM, eps, st);
            op_rope(qi, T * IHEADS, IDIM, IHEADS, 64, rope_base, md, st);
            float* Il = Ic + (size_t)ai * npage * IPAGE;
            op_idx_append(ki, Il, (const float*)lw.ik_norm.p, eps, rope_base, T, md, st);
            op_idx_select(qi, Il, sel, T, hm->nseg, CTX, md, st, idx_scores);
            if (fork)
                cu_mark(CU_JOIN);
            op_attn(q, Kl, Vl, sKV, kvt, AH, AKV, qg, att, T, hm->nseg, CTX, md, sel, st, att_tmp, idx_scores);
            gemm(lw.o, att, y, T, st);
        } else {
            const int gi = gdn_before(l) - gdn_before(l0);   // this stage's GDN layer
            float* tail = ctail + (size_t)gi * 3 * QKV;
            void* Sl = (uint8_t*)S + (size_t)gi * GV * GD * GD * sbytes();
            gemm(lw.qkv, x, qkvb, T, st);
            const int qa = cu_act(lw.qkv.type);
            const bool fork = (fl(lw.beta) && fl(lw.alpha)) || (qa >= 0 && cu_act(lw.gate.type) == qa && cu_act(lw.beta.type) == qa);
            if (fork)
                cu_mark(CU_FORK);   // the output gate's projection beside the state update (graph branches)
            gemm(lw.gate, x, z, T, st, &lw.qkv);
            if (fork)
                cu_mark(CU_BRANCH);
            gemm2(lw.beta, bb, lw.alpha, aa, x, T, st, &lw.gate);
            op_conv_silu(qkvb, tail, sC, (const float*)lw.conv.p, T, QKV, md, st);
            op_l2heads(qkvb, T, QKV, 32, GD, st);
            op_gdn(qkvb, bb, aa, (const float*)lw.A.p, (const float*)lw.dtb.p, Sl, sfmt, sS, yb, GV, T, md, st);
            if (fork)
                cu_mark(CU_JOIN);
            op_rms_gate(yb, GD, yb, GD, (const float*)lw.ssm_norm.p, T * GV, GD, eps, z, st);
            gemm(lw.ssm_out, yb, y, T, st);
        }

        op_gr_write<Sh>(R, s1, y, T, st, lw.mix_edit);
    }

    // layer l's FFN up to the experts: GR read, routing (top-k, the resident experts' plan), the shared expert; host:
    // the routing and the input rows also into the CPU experts' mapped staging (staged(T))
    void route(int l, int T, cudaStream_t st, bool host = false) {
        Layer& lw = L[l];
        gr_read(lw.ffn_hc, R, T, xf, s2, st);
        const bool fork = fl(lw.router) && fl(lw.sh_gate_inp);
        if (fork)
            cu_mark(CU_FORK);   // the routing beside the shared expert (graph branches)
        gemm2(lw.router, lg, lw.sh_gate_inp, gs, xf, T, st);
        op_route<Sh>(lg, T, ids, wts, xc->L[l].dslot, ng, gslot, goff, rows, pos, nmiss, st);
        if (host) {
            const size_t o = l * A2;
            const int A = T * TOPK;
            op_copies({ { hids + o, hwts + o, hpos + o, hxf }, { ids, wts, pos, xf }, { A, A, A, T * D } }, st);
        }
        if (fork)
            cu_mark(CU_BRANCH);
        gemm(lw.sh_gate, xf, hg, T, st);
        gemm(lw.sh_up, xf, hu, T, st, &lw.sh_gate);
        op_swiglu(hg, hu, (size_t)T * FF, st);
        gemm(lw.sh_down, hg, ys, T, st);
        if (fork)
            cu_mark(CU_JOIN);
    }

    // the resident experts: grouped gate/up, SwiGLU, grouped down, weighted sum
    void moe(int l, int T, cudaStream_t st, float* sum = nullptr) {
        const typename ExpertCache::Layer& xl = xc->L[l];
        const int A = T * TOPK, gmax = std::min({ A, (int)xl.ex.size(), NE });
        const auto* slab = xl.slab;
        const bool mma = T >= 32;   // on the tensor cores, each expert's weights read once
        cu_quant(xl.tg, xf, T, D, act, mma ? CU_GROUPED : CU_AUTO);
        if (mma) {
            cu_mma_tiles(xl.tg, D, ng, goff, gmax, tiles);
            cu_mma_grouped(xl.tg, slab, xl.ldg, xl.bytes, tiles, gslot, goff, rows, gmax, A, act, gu, 2 * FF, D);
        } else {
            cu_gemv_grouped(xl.tg, slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, act, gu, 2 * FF, D);
        }
        op_swiglu_rows<Sh>(gu, hh, A, st);
        cu_quant(xl.td, hh, A, FF, act, mma ? CU_GROUPED : CU_AUTO);
        if (mma && cu_fp4(xl.td, FF) != cu_fp4(xl.tg, D))
            cu_mma_tiles(xl.td, FF, ng, goff, gmax, tiles);
        if (mma)
            cu_mma_grouped(xl.td, slab + 2 * FF * xl.ldg, xl.ldd, xl.bytes, tiles, gslot, goff, nullptr, gmax, A, act, yd, D, FF);
        else
            cu_gemv_grouped(xl.td, slab + 2 * FF * xl.ldg, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, act, yd, D, FF);
        op_moe_gather<Sh>(yd, pos, wts, sum ? sum : yg, T, st);
    }

    // the layer's FFN sum into the residual (launched after the layer's CPU leg, which is empty unless routing missed)
    void combine(int l, int T, cudaStream_t st) {
        op_moe_combine<Sh>(y, hyr, 0, nmiss, !xc->L[l].ex.empty() ? yg : nullptr, ys, gs, T, st, R, s2, L[l].ffn_edit);
    }

    // the n-gram branch of layer l (ple_layer), ahead of its mixer: gated per branch, then a short conv
    void engram(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        gemm(lw.ple_value, e, pv, T, st);
        gemm(lw.ple_key, e, pk, T, st, &lw.ple_value);
        op_ple_gate<Sh>(R, pk, pv, (const float*)lw.ple_norm_q.p, (const float*)lw.ple_norm_k.p, (const float*)lw.ple_norm_conv.p, vt, u, T,
                        eps, st);
        op_ple_conv<Sh>(R, vt, u, phist, sP, lw.ple_conv.p, lw.ple_conv.type == fb::T_F32, T, md, st);
    }

    // The MTP layer over the step's mtp_rows rows (mm: their slots and positions, mrow: their rows of R, e: the
    // embeddings of the tokens after them), then the draft head on its mtp_drafts rows (mm->lrow). As math: R'_c = W_fh
    // RMSNorm(R; DR)_c + W_fe RMSNorm(E[next]) (nextn: R'_c = W_eh [RMSNorm(E[next]) | RMSNorm(R_c)]); one attention and
    // one MoE sublayer through their GR read / write; GR read of the mixer; the main model's lm head; the argmax is the draft.
    // With depth > 1 the chain (mtp_levels): each further level runs the layer on the draft rows' own residual R' and their
    // drafts' embeddings, one position on, into dids + level * LMAX (the draft head's probability in dprob)
    void mtp_layer(cudaStream_t st) {
        const int T = mtp_rows, nf = mtp_drafts, nl = mtp_levels;
        op_gather_idx(R, DR, mrow, T, Rm, st);
        if (!mtp_pass(T, nf, mm, dids, nullptr, nl > 1, st))
            return;

        for (int lv = 1; lv < nl; lv++) {
            op_copy(Rm, Rc, (size_t)nf * DR, st);   // (graphed: a kernel, not a cudaMemcpyAsync)
            op_embed_rows(embT, einv, dids + (lv - 1) * LMAX, nf, D, e, st);
            mtp_pass(nf, nf, mc + lv - 1, dids + lv * LMAX, dprob + lv * LMAX, lv + 1 < nl, st);
        }
    }

    // one pass of the MTP layer over T rows, their hidden input (DR a row) in Rm and the next tokens' embeddings in e,
    // at the positions m gives (its KV rows there); then the draft head on m->lrow's nf rows: argmax into did, softmax
    // probability into prob (if given), their residual R' into Rc (keep). False when there are no draft rows.
    bool mtp_pass(int T, int nf, const Meta* m, int* did, float* prob, bool keep, cudaStream_t st) {
        // its input: the hidden state (per branch) and the next token's embedding (on every branch)
        if (nextn) {   // hn rows of 2 D a branch: the normed embedding, then the branch normed with its own weights
            for (int c = 0; c < NB; c++)
                op_rms(e, D, hn + c * 2 * D, 2 * DR, (const float*)mtp.norm_embd.p, 1, T, D, eps, st);
            op_rms(Rm, D, hn + D, 2 * D, (const float*)mtp.norm_hidden.p, NB, T * NB, D, eps, st);
            gemm(mtp.fc_hidden, hn, Rm, T * NB, st);
        } else {
            op_rms(Rm, DR, hn, DR, (const float*)mtp.norm_hidden.p, 1, T, DR, eps, st);
            gemm(mtp.fc_hidden, hn, Rm, T * NB, st);
            op_rms(e, D, xf, D, (const float*)mtp.norm_embd.p, 1, T, D, eps, st);
            gemm(mtp.fc_embd, xf, y, T, st);
            op_add_streams<Sh>(Rm, y, T, st);
        }

        // attention, over the MTP layer's own KV cache
        gr_read(mtp.attn_hc, Rm, T, x, s1, st);
        gemm(mtp.q, x, qg, T, st);
        gemm(mtp.k, x, kk, T, st, &mtp.q);
        gemm(mtp.v, x, vv, T, st, &mtp.k);
        op_rms(qg, 2 * AD, q, AD, (const float*)mtp.q_norm.p, 1, T * AH, AD, eps, st);
        op_rms(kk, AD, kk, AD, (const float*)mtp.k_norm.p, 1, T * AKV, AD, eps, st);
        op_rope(q, T * AH, AD, AH, 64, rope_base, m, st);
        op_rope(kk, T * AKV, AD, AKV, 64, rope_base, m, st);
        op_kv_append(kk, vv, Km, Vm, sKm, kvt, AKV, T, m, st);
        if (!nf)
            return false;   // a prompt-only step just fills the MTP cache
        op_attn(q, Km, Vm, sKm, kvt, AH, AKV, qg, att, T, MS, CTX, m, nullptr, st, att_tmp);   // dense: its own indexer is not used
        gemm(mtp.o, att, y, T, st);
        op_gr_write<Sh>(Rm, s1, y, T, st);

        // MoE: every expert resident
        gr_read(mtp.ffn_hc, Rm, T, xf, s2, st);
        gemm(mtp.router, xf, lg, T, st);
        op_route<Sh>(lg, T, ids, wts, dslot_all, ng, gslot, goff, rows, pos, nmiss, st);
        const int A = T * TOPK, gmax = std::min(A, NE);
        const Wt &egu = mtp.exp_gu, &eup = mtp.exp_up, &edn = mtp.exp_down;
        cu_quant(egu.type, xf, T, D, act);
        if (nextn) {   // gate rows into hh, up rows into gu, then SwiGLU in hh
            cu_gemv_grouped(egu.type, egu.p, egu.ld, egu.ld * FF, ng, gslot, goff, rows, gmax, act, hh, FF, D);
            if (cu_act(eup.type) != cu_act(egu.type))
                cu_quant(eup.type, xf, T, D, act);
            cu_gemv_grouped(eup.type, eup.p, eup.ld, eup.ld * FF, ng, gslot, goff, rows, gmax, act, gu, FF, D);
            op_swiglu(hh, gu, (size_t)A * FF, st);
        } else {
            cu_gemv_grouped(egu.type, egu.p, egu.ld, egu.ld * 2 * FF, ng, gslot, goff, rows, gmax, act, gu, 2 * FF, D);
            op_swiglu_rows<Sh>(gu, hh, A, st);
        }
        cu_quant(edn.type, hh, A, FF, act);
        cu_gemv_grouped(edn.type, edn.p, edn.ld, edn.ld * D, ng, gslot, goff, nullptr, gmax, act, yd, D, FF);
        op_moe_gather<Sh>(yd, pos, wts, yg, T, st);
        gemm(mtp.sh_gate, xf, hg, T, st);
        gemm(mtp.sh_up, xf, hu, T, st, &mtp.sh_gate);
        op_swiglu(hg, hu, (size_t)T * FF, st);
        gemm(mtp.sh_down, hg, ys, T, st);
        gemm(mtp.sh_gate_inp, xf, gs, T, st);
        op_moe_combine<Sh>(y, hyr, 0, nmiss, yg, ys, gs, T, st, Rm, s2);

        // the draft rows through the mixer and the lm head (or the draft head's subset of it)
        op_gather_rows(Rm, DR, nf, Rg, m, st);
        if (keep)
            op_copy(Rc, Rg, (size_t)nf * DR, st);
        gr_read(mtp.mix, Rg, nf, x, nullptr, st);
        if (dvoc.empty()) {
            gemm(out, x, logits, nf, st);
            op_argmax_rows(logits, nf, NV, nullptr, did, st, prob, amx);
        } else {
            gemm(dhead, x, logits, nf, st);
            op_argmax_rows(logits, nf, dhead.N, dvmap, did, st, prob, amx);
        }

        return true;
    }

    // the lm head over the step's logit rows (md->lrow)
    void head(int nlog, cudaStream_t st) {
        op_gather_rows(R, DR, nlog, Rg, md, st);
        gr_read(out_hc, Rg, nlog, x, nullptr, st);
        gemm(out, x, logits, nlog, st);
    }

    // the head, then each row's sampling candidates
    void head_cand(int nlog, cudaStream_t st) {
        head(nlog, st);
        op_sample_cand(logits, nlog, NV, CAND_K, chist, csel, CCAP, cval, cidx, ccnt, st);
    }

    // sample() of logit row r from its candidates (hcval / hcidx, a superset of its best CAND_K in no order): sorted as
    // the top-k of sample() orders the whole row, so the same draw; a row whose candidates did not fit is read itself
    int sample_cand(int r, const Sampling& sp, std::mt19937& rng) {
        const int n = hccnt[r];
        if (n < 1 || n > CCAP) {
            thread_local vector<float> row(NV);
            int d0 = 0;
            CK(cudaGetDevice(&d0));
            CK(cudaSetDevice(g->device));
            CK(cudaMemcpy(row.data(), logits + (size_t)r * NV, (size_t)NV * 4, cudaMemcpyDeviceToHost));
            CK(cudaSetDevice(d0));
            return sample(row.data(), sp, rng);
        }

        return pick(hcval + (size_t)r * CCAP, hcidx + (size_t)r * CCAP, n, sp, rng);
    }

    // the draw from n candidates: values v, tokens t
    static int pick(const float* v, const int* t, int n, const Sampling& sp, std::mt19937& rng) {
        thread_local vector<int> o;
        o.resize(n);
        for (int i = 0; i < n; i++)
            o[i] = i;
        int k = sp.temp <= 0 ? 1 : std::min(sp.top_k, n);
        std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && t[a] < t[b]); });
        if (sp.temp <= 0)
            return t[o[0]];

        vector<double> p(k);
        double sum = 0;
        for (int i = 0; i < k; i++)
            sum += p[i] = std::exp((v[o[i]] - v[o[0]]) / sp.temp);
        while (k > 1 && p[k - 1] < sp.min_p)
            sum -= p[--k];
        double acc = 0;
        int m = 0;
        while (m < k) {
            acc += p[m++] / sum;
            if (acc >= sp.top_p)
                break;
        }

        std::discrete_distribution<int> dist(p.begin(), p.begin() + m);
        return t[o[dist(rng)]];
    }

    void cache_buffers() {
        if (!expert_space)
            return;

        const size_t n = xc->uploads(l0, l1) ? 2 * ExpertCache::CH + 4096 : 0;
        if (expert_space->cap == n)
            return;

        expert_up = expert_out = nullptr;
        expert_map = expert_full = nullptr;
        if (!expert_space->reserve(n)) {
            fprintf(stderr, "cannot reserve expert transfer buffers\n");
            exit(1);
        }

        if (!n)
            return;

        expert_up = expert_space->alloc(ExpertCache::CH, "upload", 4096);
        expert_out = expert_space->alloc(ExpertCache::CH, "eviction", 4096);
        expert_map = (int*)expert_space->alloc(NE * 4, "batch map");
        expert_full = (int*)expert_space->alloc(NE * 4, "cache map");
    }

    // ---- CPU pieces

    // the step's token rows t0 .. t1 - 1 into hR, the embedding in every branch
    void embed(const int* tok, const float* const* img, int t0, int t1) {
        const Tensor& t = tc.model.get("token_embd.weight");
        for (int i = t0; i < t1; i++) {
            float* r = hR + (size_t)i * DR;
            if (img[i])
                memcpy(r, img[i], D * 4);   // an image's embedding in place of its pad token
            else
                deq(t.type, t.row(tok[i]), D, r);
            for (int c = 1; c < NB; c++)
                memcpy(r + c * D, r, D * 4);
        }
    }

    // Head h's n-gram rows of a segment's tokens t0 .. t1 - 1 into he rows row0 + t, through the n-gram row cache; the
    // misses read from the file together. Token t hashes with the one (2-gram heads) or two (3-gram heads) before it;
    // an EOS, or the sequence start, cuts the window.
    void ngram_rows(const Seg& sg, int row0, int t0, int t1, int h) {
        const Tensor& tab = tc.model.get("per_layer_token_embd.weight");
        const int p0 = sg.p0;
        const size_t rb = tab.nb1();
        auto at = [&](int p) { return p < 0 ? pad : p < p0 ? sg.prev[p0 - 1 - p] : sg.tok[p - p0]; };   // the token at position p

        thread_local vector<uint8_t> buf;     // the rows
        thread_local vector<uint64_t> idx;    // their table rows
        thread_local vector<fio::Req> miss;   // reads of the rows the cache does not hold
        buf.resize((size_t)(t1 - t0) * rb);
        idx.resize(t1 - t0);
        miss.clear();
        for (int t = t0; t < t1; t++) {
            const int p = p0 + t;
            const uint64_t c0 = (uint64_t)at(p);
            const uint64_t c1 = (uint64_t)at(p - 1);
            const uint64_t c2 = c1 == (uint64_t)pad ? pad : (uint64_t)at(p - 2);
            const uint64_t mix2 = (c0 * mult[0]) ^ (c1 * mult[1]);
            const uint64_t mix3 = mix2 ^ (c2 * mult[2]);
            const uint64_t i = off[h] + (h >= 8 ? mix3 : mix2) % vsz[h];
            uint8_t* r = &buf[(size_t)(t - t0) * rb];
            idx[t - t0] = i;
            if (!tc.ngram.get(i, r))
                miss.push_back({ tab.f.get(), tab.pos((size_t)i * rb), rb, r });
        }

        if (!miss.empty() && !fio::read_batch(miss.data(), (int)miss.size())) {
            fprintf(stderr, "cannot read %s\n", tab.path.c_str());
            exit(1);
        }

        for (auto& r : miss)
            tc.ngram.put(idx[((uint8_t*)r.dst - buf.data()) / rb], (const uint8_t*)r.dst);
        for (int t = t0; t < t1; t++)
            deq(tab.type, &buf[(size_t)(t - t0) * rb], ED, he + (size_t)(row0 + t) * D + h * ED);
    }

    // the CPU experts' rows of a layer: recycled, as fresh pages cost about a millisecond of faults per prefill layer
    struct Scratch {
        static inline std::mutex mu;
        static inline vector<pair<size_t, unique_ptr<float[]>>> pool;   // free buffers, at most 8
        size_t n = 0;
        unique_ptr<float[]> p;

        float* get(size_t k) {
            lock_guard lk(mu);
            int b = -1;
            for (int i = 0; i < (int)pool.size(); i++)
                if (pool[i].first >= k && (b < 0 || pool[i].first < pool[b].first))
                    b = i;
            if (b >= 0) {
                n = pool[b].first;
                p = std::move(pool[b].second);
                pool.erase(pool.begin() + b);
            } else {
                n = k;
                p.reset(new float[k]);
            }
            return p.get();
        }

        void release() {
            if (!p)
                return;
            lock_guard lk(mu);
            pool.push_back({ n, std::move(p) });
            if (pool.size() > 8)
                pool.erase(std::min_element(pool.begin(), pool.end(), [](auto& a, auto& b) { return a.first < b.first; }));
        }

        ~Scratch() { release(); }
    };

    // one layer of one step: the assignments the CPU computes, and their work
    struct Moe {
        vector<vector<pair<int, float>>> rows;   // per expert: its (token row, weight) (sized by routing, not on the conductor)
        vector<int> used;                   // the experts with rows, largest first within each CPU domain
        vector<int> u0;                     // domain d's start at used[u0[d]]
        vector<int> ord;                    // indices of used by expert number: the sum's order
        vector<float*> xe, h, out;          // per used expert: its token rows, SwiGLU, down output (in buf)
        Scratch buf;
        int C = 1;                          // gate / up row chunks per expert (1: an item runs a whole expert)
        int Cd = 1;                         // and down row chunks
        vector<fio::BlobLru::Blob> w;       // held until the CPU experts finish
        vector<vector<int>> reads;          // per CPU domain: the experts its DRAM cache misses
        vector<vector<int>> hits;           // and those it holds
        vector<Job*> after;                 // a missed expert's gate / up, released by its read
        std::once_flag once;   // routing and split down jobs, before the first domain starts
        vector<Job*> down;
        atomic<int> columns[RC]{};
    };

    // loaded by the IO job before its expert runs
    const uint8_t* bundle(Moe& mo, int l, int ui) {
        if (xc->full)
            return xc->preloaded(l, mo.used[ui]);

        return mo.w[ui]->data();
    }

    // Routing came from the GPU (op_topk / op_moe_plan): count it, keep the assignments that are not resident, deal the
    // experts they use to the CPU domains, and gather each one's input rows; optionally reserve large misses for upload
    void routing(Moe& mo, int l, int T, int workers, vector<int>* uploads = nullptr, int min_rows = 1, bool tail = false) {
        const int* rid = hids + l * A2;
        const int* rpos = hpos + l * A2;
        const float* rwts = hwts + l * A2;
        mo.rows.resize(NE);
        int hit = 0;
        for (int i = 0; i < T * TOPK; i++) {
            xc->cnt[l * NE + rid[i]].fetch_add(1, std::memory_order_relaxed);
            if (rpos[i] < 0)
                mo.rows[rid[i]].push_back({ i / TOPK, rwts[i] });
            else {
                hit++;
                if (xc->upload)
                    xc->L[l].age[xc->L[l].slot[rid[i]]] = ++xc->L[l].clock;
            }
        }

        xc->n_hit += hit;
        xc->n_all += T * TOPK;
        xc->recent(l, rid, T * TOPK, T);
        static FILE* routes = getenv("FB_ROUTES") ? fopen(getenv("FB_ROUTES"), "wb") : nullptr;
        if (FILE* f = routes) {
            // FB_ROUTES=<file>: per layer of a step u16 l, T, then each routing's expert (+ 32768: resident); first every
            // layer's residency as 65535, l, n, its experts
            static std::mutex mu;
            lock_guard lk(mu);
            static bool head = [&] {
                for (int k = 0; k < NL; k++) {
                    vector<uint16_t> r{ 65535, (uint16_t)k, (uint16_t)xc->resident_of(k) };
                    for (int e : xc->L[k].ex)
                        if (e >= 0)
                            r.push_back((uint16_t)e);
                    fwrite(r.data(), 2, r.size(), f);
                }
                return true;
            }();
            vector<uint16_t> r{ (uint16_t)l, (uint16_t)T };
            for (int i = 0; i < T * TOPK; i++)
                r.push_back((uint16_t)(rid[i] | (rpos[i] >= 0 ? 32768 : 0)));
            fwrite(r.data(), 2, r.size(), f);
            fflush(f);
            (void)head;
        }

        if (tail && xc->skip_tail(mo.rows, rid, rpos, rwts, T, TOPK))
            memset(hyr, 0, (size_t)T * D * 4);

        if (uploads) {
            for (int e = 0; e < NE; e++)
                if ((int)mo.rows[e].size() >= min_rows)
                    uploads->push_back(e);
            std::stable_sort(uploads->begin(), uploads->end(), [&](int a, int b) { return mo.rows[a].size() < mo.rows[b].size(); });
            for (int e : *uploads)
                mo.rows[e].clear();
        }

        // largest experts first within each domain; the sum stays in expert-number order
        const int nd = (int)xc->dram.size();
        for (int d = 0; d < nd; d++) {
            mo.u0.push_back((int)mo.used.size());
            for (int i = d; i < NE; i += nd)
                if (!mo.rows[i].empty())
                    mo.used.push_back(i);
        }

        mo.u0.push_back((int)mo.used.size());
        for (int d = 0; d < nd; d++)
            std::stable_sort(mo.used.begin() + mo.u0[d], mo.used.begin() + mo.u0[d + 1],
                             [&](int a, int b) { return mo.rows[a].size() > mo.rows[b].size(); });
        const int n = (int)mo.used.size();
        for (int k = 0; k < n; k++)
            mo.ord.push_back(k);
        std::sort(mo.ord.begin(), mo.ord.end(), [&](int i, int j) { return mo.used[i] < mo.used[j]; });

        // a few misses are on the critical path, and one core reads an expert's weights too slowly: each phase's rows
        // in the chunks that finish soonest over the workers (of all the domains)
        mo.C = chunks(n, FF / cpug::g_reg.unit, workers);
        mo.Cd = mo.C > 1 ? chunks(n, D / cpug::g_reg.unit, workers) : 1;

        mo.xe.resize(n);
        mo.h.resize(n);
        mo.out.resize(n);
        mo.w.resize(n);
        size_t R = 0;
        for (int e : mo.used)
            R += mo.rows[e].size();
        float* f = R ? mo.buf.get(R * (2 * D + FF)) : nullptr;
        for (int ui = 0; ui < n; ui++) {
            const auto& r = mo.rows[mo.used[ui]];
            mo.xe[ui] = f;
            mo.h[ui] = f += r.size() * D;
            mo.out[ui] = f += r.size() * FF;
            f += r.size() * D;
            for (size_t i = 0; i < r.size(); i++)
                memcpy(mo.xe[ui] + i * D, hxf + (size_t)r[i].first * D, D * 4);
        }
    }

    // the first row of chunk k of C over w rows (whole tiles of the CPU GEMM), and the chunk of row x
    static int span(int w, int C, int k) {
        const int u = cpug::g_reg.unit;
        return (int)((int64_t)(w / u) * k / C) * u;
    }

    static int chunk_of(int w, int C, int x) {
        int k = 0;
        while (k + 1 < C && span(w, C, k + 1) <= x)
            k++;
        return k;
    }

    // chunks of each of n experts' u tiles of rows over w workers: the fewest rounds of the largest chunk (an item's own
    // cost about a quarter tile), the fewest chunks of those
    static int chunks(int n, int u, int w) {
        int best = 1;
        float t = 1e30f;
        for (int c = 1; c <= u; c++) {
            const float x = (float)((n * c + w - 1) / w) * ((u + c - 1) / c + 0.25f);
            if (x < t) {
                t = x;
                best = c;
            }
        }

        return best;
    }

    // item = (used expert, chunk of gate / up rows): its columns of SwiGLU(x Wg^T, x Wu^T)
    void expert_gu(int l, Moe& mo, int item) {
        const typename ExpertCache::Layer& xl = xc->L[l];
        const int ui = item / mo.C;
        const int r0 = span(FF, mo.C, item % mo.C), n = span(FF, mo.C, item % mo.C + 1) - r0;   // rows r0 .. r0 + n - 1
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(mo, l, ui);
        thread_local vector<uint8_t> xq;
        thread_local vector<float> gate, up;
        gate.resize((size_t)M * n);
        up.resize((size_t)M * n);
        const size_t lda = cpug::quantize(xl.tg, mo.xe[ui], M, D, xq, quant_act);   // once for both
        cpug::run(xl.tg, b + r0 * xl.ldg, xl.ldg, xq.data(), lda, M, D, gate.data(), n);
        cpug::run(xl.tg, b + (FF + r0) * xl.ldg, xl.ldg, xq.data(), lda, M, D, up.data(), n);
        for (int i = 0; i < M; i++)
            g_glue.silu_mul(gate.data() + (size_t)i * n, up.data() + (size_t)i * n, mo.h[ui] + (size_t)i * FF + r0, n);
    }

    // item = (used expert, chunk of down rows): its columns of the down projection
    void expert_down(int l, Moe& mo, int item) {
        const typename ExpertCache::Layer& xl = xc->L[l];
        const int ui = item / mo.Cd;
        const int r0 = span(D, mo.Cd, item % mo.Cd), n = span(D, mo.Cd, item % mo.Cd + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(mo, l, ui);
        thread_local vector<float> o;
        o.resize((size_t)M * n);
        cpu_gemm(xl.td, b + 2 * FF * xl.ldg + r0 * xl.ldd, xl.ldd, mo.h[ui], M, FF, o.data(), n);
        for (int i = 0; i < M; i++)
            memcpy(mo.out[ui] + (size_t)i * D + r0, o.data() + (size_t)i * n, n * 4);
    }

    // column chunk `item` of the CPU experts' weighted sum into hyr, the experts in order of number
    void reduce(Moe& mo, int T, int item) {
        const int c0 = item * (D / RC), n = D / RC;
        auto row = [&](int t) { return hyr + (size_t)t * D + c0; };   // token t's sum
        for (int t = 0; t < T; t++)
            memset(row(t), 0, n * 4);

        for (int k : mo.ord) {
            auto& r = mo.rows[mo.used[k]];
            for (size_t i = 0; i < r.size(); i++)
                g_glue.axpy(row(r[i].first), mo.out[k] + i * D + c0, r[i].second, n);
        }
    }

    // The last down chunk touching a sum column computes it, in the same expert order as the batched sum.
    void reduce_ready(Moe& mo, int T, int item) {
        const int c0 = span(D, mo.Cd, item % mo.Cd), c1 = span(D, mo.Cd, item % mo.Cd + 1);
        for (int c = c0 / (D / RC); c <= (c1 - 1) / (D / RC); c++)
            if (mo.columns[c].fetch_sub(1) == 1)
                reduce(mo, T, c);
    }

    // a token from a row of logits: greedy at temperature 0, else top-k / min-p / top-p sampling
    static int sample(const float* lo, const Sampling& sp, std::mt19937& rng) {
        if (sp.temp <= 0)
            return g_glue.argmax(lo, NV);

        int k = sp.top_k > 0 ? std::min(sp.top_k, NV) : NV;
        auto better = [&](int i, int j) { return lo[i] > lo[j] || (lo[i] == lo[j] && i < j); };
        thread_local vector<int> idx(NV);
        if (k <= 256) {
            k = g_glue.topk(lo, NV, k, idx.data());   // one pass keeping the k best, best first
        } else {
            const int c = g_glue.above(lo, NV, -INFINITY, idx.data(), NV);
            k = std::min(k, c);
            if (k == c)
                std::sort(idx.begin(), idx.begin() + c, better);
            else
                std::partial_sort(idx.begin(), idx.begin() + k, idx.begin() + c, better);
        }

        vector<double> p(k);
        double sum = 0;
        for (int i = 0; i < k; i++)
            sum += p[i] = std::exp((lo[idx[i]] - lo[idx[0]]) / sp.temp);
        while (k > 1 && p[k - 1] < sp.min_p)
            sum -= p[--k];
        double acc = 0;
        int n = 0;   // the fewest candidates with top_p of the probability
        while (n < k) {
            acc += p[n++] / sum;
            if (acc >= sp.top_p)
                break;
        }

        std::discrete_distribution<int> dist(p.begin(), p.begin() + n);
        return idx[dist(rng)];
    }
};

// one wave: the stages in layer order; the residual crosses a stage boundary through the next stage's pinned hR
template <class Sh> struct PipeT {
    using Model = ModelT<Sh>;
    using ExpertCache = typename Model::ExpertCache;
    static constexpr int D = Sh::D, NB = Sh::NB, DR = Sh::DR, NL = Sh::NL, NE = Sh::NE, TOPK = Sh::TOPK, FF = Sh::FF, NV = Sh::NV;
    static constexpr int NG = Sh::NG, ED = Sh::ED;
    vector<Model*> stages;
    int wave = 0;
    int residual = 0;   // residual_format at stage boundaries: 0 f32, 1 bf16 (read at plan time)

    // the stage of layer l
    Model& at(int l) {
        for (Model* m : stages)
            if (l < m->l1)
                return *m;
        return *stages.back();
    }

    Model& last() { return *stages.back(); }

    Job* cpu_experts(Step* s, Model* m, const shared_ptr<typename Model::Moe>& mo, int l, int T, Job* ready, function<void()> route = {}) {
        auto* xc = m->xc;
        Job* sum = add_job(s, m->cpu, K_COMBINE, l);
        sum->prep = [mo](Job& j) {
            mo->w.clear();
            j.items = mo->used.empty() || mo->C > 1 ? 0 : Model::RC;
        };

        sum->cpu = [m, mo, T](Job&, int i) { m->reduce(*mo, T, i); };
        auto gate_up = [m, mo, l](int item) {   // chunk item % C of expert item / C (C 1: its down rows too)
            m->expert_gu(l, *mo, item);
            if (mo->C == 1)
                m->expert_down(l, *mo, item);
            else
                release(mo->down[item / mo->C]);
        };

        // per CPU domain: the experts in its DRAM cache start at once (gu, released by rd's prep), each missed one when
        // its read is done, so the reads overlap the CPU's work
        for (int d = 0; d < (int)xc->lane.size(); d++) {
            Job* gu = add_job(s, xc->lane[d], K_EXPERTS, l);
            gu->wait = 1;
            gu->deps.push_back(ready);   // (for the hop statistics)
            gu->prep = [mo, d](Job& j) { j.items = (int)mo->hits[d].size() * mo->C; };
            gu->cpu = [mo, d, gate_up](Job&, int i) { gate_up(mo->hits[d][i / mo->C] * mo->C + i % mo->C); };
            edge(gu, sum);

            Job* rd = add_job(s, xc->io, K_LOAD, l);
            rd->prep = [=](Job& j) {
                std::call_once(mo->once, [&] {
                    if (route)
                        route();
                    mo->reads.resize(xc->lane.size());
                    mo->hits.resize(xc->lane.size());
                    mo->after.resize(mo->used.size());
                    if (!mo->used.empty()) {   // a batch of misses reached the CPU: a mark with its experts
                        const uint64_t t = now_ns();
                        xc->n_miss += mo->used.size();
                        for (int e : mo->used)
                            s->cpu_rows += (int)mo->rows[e].size();
                        if (g_tel.xrow >= 0)
                            g_tel.emit({ t, t, s->id, (uint32_t)mo->used.size(), (uint16_t)g_tel.xrow, K_EXPERTS, (uint8_t)s->wave,
                                         (int16_t)l, 0 });
                    }

                    if (mo->C == 1 || mo->used.empty())
                        return;

                    // Only routing extends this layer's graph; no expert can start before it returns.
                    mo->down.resize(mo->used.size());
                    for (int c = 0; c < Model::RC; c++) {
                        const int first = Model::chunk_of(D, mo->Cd, c * (D / Model::RC));
                        const int last = Model::chunk_of(D, mo->Cd, (c + 1) * (D / Model::RC) - 1);
                        mo->columns[c] = (int)mo->used.size() * (last - first + 1);
                    }

                    for (int dom = 0; dom < (int)xc->lane.size(); dom++) {
                        for (int ui = mo->u0[dom]; ui < mo->u0[dom + 1]; ui++) {
                            Job* down = mo->down[ui] = add_job(s, xc->lane[dom], K_EXPERTS, l);
                            down->items = mo->Cd;
                            down->wait = mo->C;   // its gate / up chunks
                            down->cpu = [=](Job&, int i) {
                                m->expert_down(l, *mo, ui * mo->Cd + i);
                                m->reduce_ready(*mo, T, i);
                            };

                            edge(down, sum);
                        }
                    }

                    s->left += (int)mo->down.size();
                });

                if (xc->full)
                    xc->full_hits += mo->u0[d + 1] - mo->u0[d];
                for (int ui = mo->u0[d]; ui < mo->u0[d + 1]; ui++) {
                    if (!xc->full) {
                        auto& cache = *xc->dram[d];
                        mo->w[ui] = cache.find((uint64_t)l * NE + mo->used[ui]);
                        if (!mo->w[ui]) {
                            Job* g = mo->after[ui] = add_job(s, xc->lane[d], K_EXPERTS, l);
                            g->items = mo->C;
                            g->wait = 1;
                            g->cpu = [mo, ui, gate_up](Job&, int i) { gate_up(ui * mo->C + i); };
                            edge(g, sum);
                            s->left++;
                            mo->reads[d].push_back(ui);
                            continue;
                        }

                        cache.hits++;
                    }

                    mo->hits[d].push_back(ui);
                }

                j.items = (int)mo->reads[d].size();
                release(gu);
            };

            rd->cpu = [xc, mo, l, d, prompt = s->prefill > 0](Job&, int i) {
                const int ui = mo->reads[d][i];
                mo->w[ui] = xc->bundle(l, mo->used[ui], true, prompt);
                release(mo->after[ui]);
            };

            edge(ready, rd);
        }

        Job* done = add_job(s, m->cpu, K_COMBINE, l);   // the rows back to the pool once summed
        done->prep = [mo](Job& j) {
            j.items = 0;
            mo->buf.release();
        };

        edge(sum, done);
        return sum;
    }

    Job* upload_experts(Step* s, Model* m, int l, int T, Job* rt, int min_rows) {
        Lane* gpu = rt->lane;
        auto* xc = m->xc;
        auto& xl = xc->L[l];
        auto miss = make_shared<vector<int>>();
        auto mo = min_rows > 1 ? make_shared<typename Model::Moe>() : nullptr;
        int nw = 0;
        for (CpuLane* c : xc->lane)
            nw += c->workers;
        Job* copy = add_job(s, gpu, K_COPY, l, 2);
        copy->what = mo ? C_TO_CPU : C_ROUTING;
        copy->gpu = [m, mo, l, T](Job&, void* st) {
            CK(cudaMemcpyAsync(m->hids + l * Model::A2, m->ids, T * TOPK * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
            CK(cudaMemcpyAsync(m->hpos + l * Model::A2, m->pos, T * TOPK * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
            if (mo) {
                CK(cudaMemcpyAsync(m->hwts + l * Model::A2, m->wts, T * TOPK * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                CK(cudaMemcpyAsync(m->hxf, m->xf, (size_t)T * D * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
            }
        };

        copy->aux = (uint32_t)((size_t)T * (2 * TOPK * 4 + (mo ? TOPK * 4 + D * 4 : 0)));
        edge(rt, copy);
        Job* count = add_job(s, m->cpu, K_ROUTE, l);
        auto route = [m, xc, miss, mo, nw, l, T, min_rows](Job&, int) {
            if (mo) {
                m->routing(*mo, l, T, nw, miss.get(), min_rows);
                std::copy(xc->L[l].slot.begin(), xc->L[l].slot.end(), m->expert_full);
                return;
            }

            int uses[NE] = {}, hit = 0;
            for (int i = 0; i < T * TOPK; i++) {
                const int e = m->hids[l * Model::A2 + i];
                xc->cnt[l * NE + e]++;
                if (m->hpos[l * Model::A2 + i] < 0)
                    uses[e]++;
                else {
                    hit++;
                    xc->L[l].age[xc->L[l].slot[e]] = ++xc->L[l].clock;
                }
            }

            for (int e = 0; e < NE; e++)
                if (uses[e])
                    miss->push_back(e);
            std::stable_sort(miss->begin(), miss->end(), [&](int a, int b) { return uses[a] < uses[b]; });
            xc->n_hit += hit;
            xc->n_all += T * TOPK;
            std::copy(xc->L[l].slot.begin(), xc->L[l].slot.end(), m->expert_full);
        };

        edge(copy, count);
        Job* resident = add_job(s, gpu, K_EXPERTS, l);
        resident->gpu = [m, l, T](Job&, void* st) { m->run(l * 8 + 2, T, (cudaStream_t)st, [=](cudaStream_t sq) { m->moe(l, T, sq); }); };
        edge(rt, resident);

        // CPU experts need only the routing copy; slot reuse must also wait for resident GPU work.
        Job* reuse = add_job(s, m->cpu, K_ROUTE, l);
        reuse->items = 0;
        edge(resident, reuse);
        edge(count, reuse);

        Job* cb = add_job(s, gpu, K_COMBINE, l);
        cb->gpu = [m, miss, mo, l, T](Job&, void* st) {
            auto q = (cudaStream_t)st;
            if (!miss->empty()) {
                CK(cudaMemcpyAsync(m->xc->L[l].dslot, m->expert_full, NE * 4, cudaMemcpyHostToDevice, q));
                CK(cudaMemsetAsync(m->nmiss, 0, sizeof(int), q));
            }

            if (mo)
                CK(cudaMemsetAsync(m->nmiss, mo->used.empty() ? 0 : 1, sizeof(int), q));   // combine tests only zero/nonzero
            m->run(l * 8 + 3, T, q, [=](cudaStream_t sq) { m->combine(l, T, sq); });
        };

        if (T <= 4) {   // queue short GPU jobs early; keep the measured bulk schedule
            edge(resident, cb);
            edge(count, cb);
        } else
            edge(reuse, cb);
        if (mo) {
            Job* sum = cpu_experts(s, m, mo, l, T, count);
            edge(sum, cb);
        }

        const int batch = (int)std::min(xl.ex.size(), ExpertCache::CH / xl.bytes);
        const size_t bytes = 2 * FF * xl.ldg + D * xl.ldd;
        count->prep = [route, miss](Job& j) {
            route(j, 0);
            j.items = miss->empty() ? 0 : 1;
        };

        count->cpu = [=](Job&, int) {
            // This layer's routing is the step's only graph builder; count holds completion until its children exist.
            const size_t before = s->jobs.size();
            Job* prev = reuse;
            Job* kept = reuse;
            for (int first = 0; first < (int)miss->size(); first += batch) {
                auto swaps = make_shared<typename ExpertCache::Swaps>();
                Job* choose = add_job(s, m->cpu, K_ROUTE, l);
                choose->cpu = [xc, m, miss, swaps, l, first, batch](Job&, int) {
                    xc->choose(l, *miss, first, batch, *swaps, m->expert_map, m->expert_full);
                };

                edge(prev, choose);
                if (kept != prev)
                    edge(kept, choose);
                Job* rd = add_job(s, xc->io, K_LOAD, l);
                rd->prep = [swaps](Job& j) { j.items = (int)swaps->size(); };
                rd->cpu = [xc, m, swaps, l](Job&, int i) { xc->fetch(l, (*swaps)[i], m->expert_up + i * xc->L[l].bytes); };
                edge(choose, rd);
                Job* out = add_job(s, gpu, K_COPY, l, 2);
                out->what = C_XOUT;
                out->gpu = [xc, m, swaps, l, bytes](Job& j, void* st) {
                    auto& y = xc->L[l];
                    for (size_t i = 0; i < swaps->size(); i++) {
                        if (!(*swaps)[i].keep)
                            continue;

                        CK(cudaMemcpyAsync(m->expert_out + i * y.bytes, y.slab + (*swaps)[i].slot * y.bytes, bytes, cudaMemcpyDeviceToHost,
                                           (cudaStream_t)st));
                        j.aux += (uint32_t)bytes;
                    }

                    xc->demoted += j.aux;
                };

                edge(choose, out);
                kept = add_job(s, xc->io, K_LOAD, l);
                kept->prep = [swaps](Job& j) { j.items = (int)swaps->size(); };
                kept->cpu = [xc, m, swaps, l](Job&, int i) { xc->retain(l, (*swaps)[i], m->expert_out + i * xc->L[l].bytes); };
                edge(out, kept);
                edge(rd, kept);
                Job* up = add_job(s, gpu, K_COPY, l, 1);
                up->what = C_XIN;
                up->gpu = [xc, m, swaps, l, bytes](Job& j, void* st) {
                    auto& y = xc->L[l];
                    if (swaps->empty())
                        return;

                    for (size_t i = 0; i < swaps->size(); i++)
                        CK(cudaMemcpyAsync(y.slab + (*swaps)[i].slot * y.bytes, m->expert_up + i * y.bytes, bytes, cudaMemcpyHostToDevice,
                                           (cudaStream_t)st));
                    CK(cudaMemcpyAsync(y.dslot, m->expert_map, NE * 4, cudaMemcpyHostToDevice, (cudaStream_t)st));
                    j.aux = (uint32_t)(swaps->size() * bytes);
                    xc->uploaded += j.aux;
                };

                edge(rd, up);
                edge(out, up);
                prev = add_job(s, gpu, K_EXPERTS, l);
                prev->gpu = [m, swaps, l, T](Job&, void* st) {
                    if (swaps->empty())
                        return;

                    m->run(l * 8 + 5, T, (cudaStream_t)st, [=](cudaStream_t q) {
                        op_moe_plan<Sh>(m->ids, m->xc->L[l].dslot, T, m->ng, m->gslot, m->goff, m->rows, m->pos, m->nmiss, q);
                        m->moe(l, T, q, m->y);
                        op_add(m->yg, m->y, (size_t)T * D, q);
                    });
                };

                edge(up, prev);
            }

            if (prev != reuse)
                edge(prev, cb);
            if (kept != reuse)
                edge(kept, cb);
            s->left += (int)(s->jobs.size() - before);
        };

        Job* unlock = add_job(s, m->cpu, K_ROUTE, l);
        unlock->prep = [xc, l](Job& j) {
            j.items = 0;
            xc->gate[l].unlock();
        };

        edge(cb, unlock);
        return cb;
    }

    // One step of this wave: each segment's tokens at its sequence's next positions. The jobs per layer: the mixer,
    // routing, experts (GPU with a CPU leg or uploads for cache misses), then combine.
    // Graph keys: layer * 8 + job (0 mixer, 1 route, 2 experts, 3 combine, 4 n-gram, 5 uploads; head NL * 8).
    Step* plan(shared_ptr<vector<Seg>> segs, uint32_t id, bool mtp = true, shared_ptr<Chain> after = {}, shared_ptr<Chain> sig = {}) {
        heap::Scope scope(heap::Scheduler);
        auto* s = new Step;
        s->id = id;
        s->wave = wave;
        s->t0 = now_ns();

        // the metadata: segments, each token's position and slot, the logit rows (a copy for every stage)
        vector<Seg>& sg = *segs;
        Meta& M = *stages[0]->hm;
        meta_init(M);
        int T = 0, nsample = 0, longest_prompt = 0;
        bool fresh = false;
        auto tok = make_shared<vector<int>>();            // every token of the step
        auto img = make_shared<vector<const float*>>();   // and its image embedding (null: text)
        M.nseg = (int)sg.size();
        M.nlog = 0;
        M.n2 = stages[0]->n2;
        M.nc = stages[0]->nc();
        M.nb = stages[0]->nbuf;
        for (int i = 0; i < M.nseg; i++) {
            Seg& g = sg[i];
            const int n = (int)g.tok.size(), p0 = (int)(g.sq->toks.size() + g.sq->ahead.size());
            M.s0[i] = T;
            M.sn[i] = n;
            M.sslot[i] = g.sq->slot;
            M.sbuf[i] = g.sq->sbuf;
            M.ckpt[i] = g.draft >= 0 ? 0 : -1;   // with drafts: the state after each token but the last too
            g.p0 = p0;
            for (int k = 0; k < 2; k++) {
                const int p = p0 - 1 - k, nt = (int)g.sq->toks.size();
                g.prev[k] = p < 0 ? -1 : p < nt ? g.sq->toks[p] : g.sq->ahead[p - nt];
            }
            for (int k = 0; k < n; k++) {
                M.pos[T + k] = p0 + k;
                M.slot[T + k] = g.sq->slot;
                M.tseg[T + k] = i;
                g.sq->rope(p0 + k, M.rp[T + k]);
                img->push_back(g.sq->erow(p0 + k));
            }

            M.poff[i] = M.npages;
            std::copy(g.sq->pages.begin(), g.sq->pages.end(), M.page + M.npages);
            M.npages += (int)g.sq->pages.size();
            g.lrow0 = M.nlog;
            for (int k = n - g.nlog; k < n; k++)
                M.lrow[M.nlog++] = T + k;
            tok->insert(tok->end(), g.tok.begin(), g.tok.end());
            T += n;
            nsample += g.sample;
            fresh |= g.fresh;
            if (g.prompt) {
                s->prefill += n;
                longest_prompt = std::max(longest_prompt, n);
            }
        }

        M.T = T;
        for (size_t k = 1; k < stages.size(); k++)
            memcpy(stages[k]->hm, &M, meta_bytes(M));
        s->tokens = T;
        s->result = nsample;
        const int nlog = M.nlog;

        // a chained step: the waits and signals (rt/qfn.h Chain)
        Job* gate = nullptr;   // after the earlier step is finished
        auto chained = [&](Job* j, int i) {
            if (after)
                after->after(i, j);
            if (sig) {
                Job* t = add_job(s, stages[0]->cpu, K_ROUTE, i < NL ? i : -1);
                t->prep = [sig, i](Job& t) {
                    t.items = 0;
                    sig->signal(i);
                };

                edge(j, t);
            }
        };

        if (after) {
            gate = add_job(s, stages[0]->cpu, K_ROUTE, -1);
            gate->prep = [](Job& j) { j.items = 0; };
            after->after(NL + 1, gate);
        }

        // without an MTP pass the later step's waits for none
        auto no_mtp = [&] {
            if (sig)
                sig->signal(NL);
            return s;
        };

        // job builders: a copy or GPU work on a stage's GPU, CPU work (one item, or `items`) on the shared queue
        auto copy = [&](Model& m, Copy what, int l, int dir, void* dst, const void* src, size_t n) {
            Job* j = add_job(s, m.g, K_COPY, l, dir);
            j->gpu = [dst, src, n](Job&, void* st) { CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, (cudaStream_t)st)); };
            j->aux = (uint32_t)n;
            j->what = what;
            return j;
        };

        auto gpu = [&](Model& m, Kind k, int l, function<void(cudaStream_t)> fn) {
            Job* j = add_job(s, m.g, k, l, 0);
            j->gpu = [fn](Job&, void* st) { fn((cudaStream_t)st); };
            return j;
        };

        auto cpu1 = [&](Kind k, int l, function<void()> fn) {
            Job* j = add_job(s, stages[0]->cpu, k, l);
            j->cpu = [fn](Job&, int) { fn(); };
            return j;
        };

        auto cpun = [&](Kind k, int l, int items, function<void(int)> fn) {
            Job* j = add_job(s, stages[0]->cpu, k, l);
            j->items = items;
            j->cpu = [fn](Job&, int i) { fn(i); };
            return j;
        };

        // per stage: the step's metadata and (for new sequences) their state reset, ahead of its first compute job
        vector<vector<Job*>> pre(stages.size());
        for (size_t k = 0; k < stages.size(); k++) {
            Model* m = stages[k];
            pre[k].push_back(copy(*m, C_META, -1, 1, m->md, m->hm, meta_bytes(*m->hm)));
            if (fresh) {
                pre[k].push_back(gpu(*m, K_LOAD, -1, [m, segs](cudaStream_t q) {
                    for (auto& g : *segs)
                        if (g.fresh)
                            m->reset(g.sq->slot, q);
                }));
            }
        }

        auto enter = [&](Model* m, Job* j) {   // j is the stage's first compute job
            const size_t k = std::find(stages.begin(), stages.end(), m) - stages.begin();
            for (Job* p : pre[k])
                edge(p, j);
            pre[k].clear();
        };

        // token reads and embedding on IO workers, up to stage 0
        Model* m0 = stages[0];
        const int nr = (T + Model::ER - 1) / Model::ER;
        Job* emb = cpun(K_EMBED, -1, nr,
                        [m0, tok, img, T](int i) { m0->embed(tok->data(), img->data(), i * Model::ER, std::min(T, (i + 1) * Model::ER)); });
        emb->lane = m0->xc->io;
        Job* prev = copy(*m0, C_EMBED, -1, 1, m0->R, m0->hR, (size_t)T * DR * 4);
        edge(emb, prev);

        // the n-gram rows on IO workers, up to their layer's stage: head i % NG of the rows i / NG * ER .. of the step, over
        // its segments (row cache misses read in parallel)
        Model* pm = &at(m0->ple_layer);
        Job* ngram = cpun(K_NGRAM, pm->ple_layer, nr * NG, [pm, segs](int i) {
            const int r0 = i / NG * Model::ER, r1 = r0 + Model::ER;
            int r = 0;
            for (auto& g : *segs) {
                const int n = (int)g.tok.size();
                if (r < r1 && r + n > r0)
                    pm->ngram_rows(g, r, std::max(r0 - r, 0), std::min(r1 - r, n), i % NG);
                r += n;
            }
        });

        Job* ngram_up = copy(*pm, C_NGRAM, pm->ple_layer, 1, pm->e, pm->he, (size_t)T * D * 4);
        ngram->lane = pm->xc->io;
        edge(ngram, ngram_up);

        Job* last_routing = nullptr;   // the previous layer's routing copy
        vector<Job*> fups;             // the DFlash2 taps of earlier stages, uploaded to the last
        for (int l = 0; l < NL; l++) {
            Model* m = &at(l);

            // stage boundary: the residual through this stage's pinned hR; bf16 is packed into the sending stage's Rh
            // scratch and unpacked from the receiving stage's
            if (l == m->l0 && l > 0) {
                Model* src = &at(l - 1);
                if (m->df_on())
                    Model::Df::carry(s, *this, l, T, prev, fups);
                const int rf = residual;
                const size_t rb = (size_t)T * DR * (rf ? 2 : 4);
                if (rf) {
                    Job* pack = gpu(*src, K_COPY, l,
                                    [src, T](cudaStream_t q) { op_to_half(src->R, (uint16_t*)src->Rh, (size_t)T * DR, true, q); });
                    pack->what = C_RESIDUAL;
                    edge(prev, pack);
                    prev = pack;
                }

                Job* down = copy(*src, C_RESIDUAL, l, 2, m->hR, rf ? (const void*)src->Rh : src->R, rb);
                edge(prev, down);

                Job* up = copy(*m, C_RESIDUAL, l, 1, rf ? (void*)m->Rh : m->R, m->hR, rb);
                edge(down, up);
                prev = up;
                if (rf) {
                    Job* unpack = gpu(*m, K_COPY, l, [m, T](cudaStream_t q) {
                        op_from_half((const uint16_t*)m->Rh, m->R, (size_t)T * DR, true, q);
                    });
                    unpack->what = C_RESIDUAL;
                    enter(m, unpack);
                    edge(up, unpack);
                    prev = unpack;
                }
                if (src->l0 == 0) {   // the step has left stage 0: tell the conductor
                    Job* p0 = cpu1(K_PLAN, l, [s] {
                        s->past0 = true;
                        g_inbox.wake();
                    });

                    edge(down, p0);
                }
            }

            // the n-gram branch, ahead of its layer's mixer
            if (l == m->ple_layer) {
                Job* pj = gpu(*m, K_ENGRAM, l,
                              [m, l, T](cudaStream_t q) { m->run(l * 8 + 4, T, q, [=](cudaStream_t sq) { m->engram(l, T, sq); }); });
                enter(m, pj);
                edge(prev, pj);
                edge(ngram_up, pj);
                chained(pj, NL + 2);
                prev = pj;
            }

            // the mixer, then the routing and the shared expert
            Job* mix = gpu(*m, l % 4 == 3 ? K_QSA : K_GDN, l,
                           [m, l, T](cudaStream_t q) { m->run(l * 8, T, q, [=](cudaStream_t sq) { m->mixer(l, T, sq); }); });
            enter(m, mix);
            edge(prev, mix);
            chained(mix, l);
            const bool movable = m->xc->uploads(l, l + 1);
            const bool upload = movable && (!m->xc->hybrid || longest_prompt >= m->xc->min_prefill);
            const int min_rows = m->xc->prefill_rows && longest_prompt >= m->xc->min_prefill ? m->xc->prefill_rows : m->xc->min_rows;
            const bool leg = !upload && (int)m->xc->L[l].ex.size() < NE;   // a CPU leg (some expert can miss)
            const bool host = leg && m->staged(T);                           // its input staged by the routing graph
            Job* rt = gpu(*m, K_ROUTE, l, [m, l, T](cudaStream_t q) {
                m->run(l * 8 + 1, T, q, [=](cudaStream_t sq) { m->route(l, T, sq, m->staged(T)); });
            });
            edge(mix, rt);
            if (movable) {
                Job* lock = add_job(s, &m->xc->gate[l], K_ROUTE, l);
                edge(prev, lock);
                edge(lock, rt);
            }

            if (last_routing && last_routing->lane == rt->lane)
                edge(last_routing, rt);   // copied before it is overwritten
            if (upload) {
                prev = upload_experts(s, m, l, T, rt, min_rows);
                last_routing = nullptr;
                continue;
            }

            // the CPU leg, unless every expert is resident (nothing can miss)
            Job* cpu_sum = nullptr;
            if (!leg) {
                m->xc->n_hit += T * TOPK;
                m->xc->n_all += T * TOPK;
            } else {
                // the routing and the experts' input rows to the CPU: from the routing graph for small steps, else a copy
                Job* to_cpu = rt;
                if (!host) {
                    to_cpu = add_job(s, m->g, K_COPY, l, 2);
                    to_cpu->what = C_TO_CPU;
                    to_cpu->gpu = [m, l, T](Job&, void* st) {
                        const size_t A = (size_t)T * TOPK, o = l * Model::A2;
                        CK(cudaMemcpyAsync(m->hids + o, m->ids, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                        CK(cudaMemcpyAsync(m->hwts + o, m->wts, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                        CK(cudaMemcpyAsync(m->hpos + o, m->pos, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                        CK(cudaMemcpyAsync(m->hxf, m->xf, (size_t)T * D * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                    };

                    to_cpu->aux = (uint32_t)((size_t)T * (3 * TOPK * 4 + D * 4));
                    edge(rt, to_cpu);
                    last_routing = to_cpu;
                }

                // CPU experts by domain, split across workers only when there are few; their sum goes to mapped hyr
                auto mo = make_shared<typename Model::Moe>();
                int nw = 0;
                for (CpuLane* c : m->xc->lane)
                    nw += c->workers;
                cpu_sum = cpu_experts(s, m, mo, l, T, to_cpu, [=] { m->routing(*mo, l, T, nw, nullptr, 1, m->xc->tail && !s->prefill); });
            }

            // the resident experts, then the combine
            Job* gx = nullptr;
            if (!m->xc->L[l].ex.empty()) {
                gx = gpu(*m, K_EXPERTS, l,
                         [m, l, T](cudaStream_t q) { m->run(l * 8 + 2, T, q, [=](cudaStream_t sq) { m->moe(l, T, sq); }); });
                edge(rt, gx);
            }

            Job* cb = gpu(*m, K_COMBINE, l,
                          [m, l, T](cudaStream_t q) { m->run(l * 8 + 3, T, q, [=](cudaStream_t sq) { m->combine(l, T, sq); }); });
            edge(gx ? gx : rt, cb);
            if (cpu_sum)
                edge(cpu_sum, cb);   // a completion edge: with no misses it completes as soon as the routing lands
            if (movable) {
                Job* unlock = add_job(s, m->cpu, K_ROUTE, l);
                unlock->prep = [m, l](Job& j) {
                    j.items = 0;
                    m->xc->gate[l].unlock();
                };

                edge(cb, unlock);
            }

            prev = cb;
        }

        // the head and its logits to the CPU (only prompt chunks that do not end their prompt: none); only each row's
        // sampling candidates when every sampled row samples from its best CAND_K, nothing adjusting its logits
        Model* h = &last();
        bool cand = sample_cands && nsample > 0;
        for (Seg& g : sg)
            cand &= !g.sample || g.sq->plain(Model::CAND_K);

        Job* seed = nullptr;   // the DFlash2 drafter's context, behind the head
        auto df_seed = [&](Job* after) {
            if (!h->df_on())
                return;

            seed = Model::Df::seed_job(s, h, stages[0]->cpu, tok, T, NL * 8 + 1, after, fups);
            Model::Df::mind_job(s, h, stages[0]->cpu, sg, tok, seed);
        };

        if (!nlog)
            df_seed(prev);
        if (nlog) {
            Job* hd = gpu(*h, K_HEAD, -1, [h, nlog, cand](cudaStream_t q) {
                if (cand)
                    h->run(NL * 8 + 6, nlog, q, [=](cudaStream_t sq) { h->head_cand(nlog, sq); });
                else
                    h->run(NL * 8, nlog, q, [=](cudaStream_t sq) { h->head(nlog, sq); });
            });
            edge(prev, hd);
            Job* logits_d2h;
            if (cand) {
                logits_d2h = add_job(s, h->g, K_COPY, -1, 2);
                logits_d2h->what = C_LOGITS;
                logits_d2h->aux = (uint32_t)(nlog * (2 * Model::CCAP + 1) * 4);
                logits_d2h->gpu = [h, nlog](Job&, void* q) {
                    const size_t n = (size_t)nlog * Model::CCAP * 4;
                    CK(cudaMemcpyAsync(h->hccnt, h->ccnt, (size_t)nlog * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                    CK(cudaMemcpyAsync(h->hcval, h->cval, n, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                    CK(cudaMemcpyAsync(h->hcidx, h->cidx, n, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                };
            } else {
                logits_d2h = copy(*h, C_LOGITS, -1, 2, h->hlogits, h->logits, (size_t)nlog * NV * 4);
            }
            edge(hd, logits_d2h);
            df_seed(hd);
            if (!nsample)
                return no_mtp();

            prev = logits_d2h;
        }

        // sampling: one work item per sampled segment
        auto idx = make_shared<vector<int>>();
        for (int i = 0; i < (int)sg.size(); i++)
            if (sg[i].sample)
                idx->push_back(i);
        Job* smp = add_job(s, stages[0]->cpu, K_HEAD, -1);
        smp->items = nsample;
        smp->cpu = [h, segs, idx, cand](Job&, int i) {
            Seg& g = (*segs)[(*idx)[i]];
            thread_local vector<float> row(NV);
            auto at = [&](int k) { return (const float*)h->hlogits + (size_t)(g.lrow0 + k) * NV; };   // logits row lrow0 + k
            auto ban = [&](const float* lo, int k) {
                return g.sq->adjust(lo, row, g.tok, g.draft >= 0 ? k + 1 : (int)g.tok.size(), k, g.out);
            };
            auto draw = [&](int k) {   // row k's sample
                return cand ? h->sample_cand(g.lrow0 + k, g.sq->smp, g.sq->rng) : Model::sample(ban(at(k), k), g.sq->smp, g.sq->rng);
            };

            if (g.draft >= 0) {   // speculative: sampling each row as usual and keeping its draft only if it comes out is exact
                g.out = draw(0);
                g.outs.assign(1, g.out);
                for (int k = 1; k < (int)g.tok.size() && g.outs[k - 1] == g.tok[k]; k++)
                    g.outs.push_back(draw(k));
                g.acc = (int)g.outs.size();
                if (g.acc >= 2)
                    g.out2 = g.outs[1];
                if (h->df_on())
                    h->df.stood(g);
            } else {
                g.out = draw(g.nlog - 1);
            }
        };

        edge(prev, smp);
        if (gate)
            edge(gate, smp);

        if (h->df_on()) {
            no_mtp();   // (the later step of a chain reads no state the drafts do)
            if (mtp)
                Model::Df::draft_jobs(s, h, stages[0]->cpu, segs, NL * 8 + 1, smp, seed);
            return s;
        }

        if (!h->has_mtp || !mtp)
            return no_mtp();

        // The MTP pass: its rows are every row of the step whose next token is known now (a rejected draft's row is
        // not), each with that token's embedding; a draft from the last row of each sampled segment; with depth > 1 the
        // chain's levels, a row per draft row each, one position further on
        const int Tm0 = T;
        Job* mtp_in = add_job(s, h->xc->io, K_MTP, -1);
        mtp_in->cpu = [h, segs](Job&, int) {
            const fbr::Tensor& te = h->tc.model.get("token_embd.weight");
            Meta& Mm = *h->hmm;
            meta_init(Mm);
            for (int lv = 1; lv < h->depth; lv++)
                meta_init(h->hmc[lv - 1]);
            int n = 0, nf = 0, r = 0, i = 0;   // rows, draft rows, the segment's first row of the step, the segment
            auto row = [&](const Seg& g, int k, int next) {
                h->hmrow[n] = r + k;
                Mm.pos[n] = g.p0 + k;
                Mm.slot[n] = g.sq->slot;
                Mm.tseg[n] = i;
                g.sq->rope(g.p0 + k, Mm.rp[n]);
                deq(te.type, te.row(next), D, h->hme + (size_t)n * D);
                n++;
            };

            for (Seg& g : *segs) {
                const int len = (int)g.tok.size();
                Mm.s0[i] = n;
                Mm.poff[i] = Mm.npages;
                std::copy(g.sq->pages.begin(), g.sq->pages.end(), Mm.page + Mm.npages);
                Mm.npages += (int)g.sq->pages.size();
                if (g.draft >= 0) {
                    for (int k = 0; k < g.acc; k++)
                        row(g, k, g.outs[k]);
                } else {
                    for (int k = 0; k < len; k++) {
                        const int next = k + 1 < len ? g.tok[k + 1] : g.sample ? g.out : g.follow;
                        if (next >= 0)
                            row(g, k, next);
                    }
                }

                if (g.sample) {
                    // the chain (when it may be verified): level lv at position p + lv when the sequence's pages and the
                    // step's attention reach it, else at position 0 of the trash page (its draft unused)
                    const int p = Mm.pos[n - 1], room = (int)g.sq->pages.size() * KP;
                    g.mchain = 0;
                    for (int lv = 1; lv < h->depth; lv++) {
                        Meta& C = h->hmc[lv - 1];
                        const bool ok = g.chain_ok && p + lv < room && p + lv < CTX && g.mchain == lv - 1;
                        g.mchain += ok;
                        C.pos[nf] = ok ? p + lv : 0;
                        C.slot[nf] = C.sslot[nf] = g.sq->slot;
                        C.tseg[nf] = C.s0[nf] = C.lrow[nf] = nf;
                        C.sn[nf] = 1;
                        g.sq->rope(C.pos[nf], C.rp[nf]);
                        C.poff[nf] = C.npages;
                        if (ok) {
                            std::copy(g.sq->pages.begin(), g.sq->pages.end(), C.page + C.npages);
                            C.npages += (int)g.sq->pages.size();
                        } else {
                            C.page[C.npages++] = h->trash;
                        }
                    }

                    g.mfull = nf;
                    Mm.lrow[nf++] = n - 1;
                }

                Mm.sn[i] = n - Mm.s0[i];
                r += len;
                i++;
            }

            Mm.T = n;
            Mm.nlog = nf;
            Mm.nseg = i;
            Mm.n2 = Mm.nc = 0;
            h->mtp_levels = std::any_of(segs->begin(), segs->end(), [](const Seg& g) { return g.sample && g.chain_ok; }) ? h->depth : 1;
            for (int lv = 1; lv < h->depth; lv++) {
                Meta& C = h->hmc[lv - 1];
                C.T = C.nlog = C.nseg = nf;
                C.n2 = C.nc = 0;
            }

            h->mtp_rows = n;
            h->mtp_drafts = nf;
        };

        edge(smp, mtp_in);
        Job* mtp_up = add_job(s, h->g, K_COPY, -1, 1);   // meta, rows and embeddings (sizes bound by the step's rows)
        mtp_up->what = C_MTP;
        mtp_up->gpu = [h, Tm0](Job&, void* q) {
            CK(cudaMemcpyAsync(h->mm, h->hmm, meta_bytes(*h->hmm), cudaMemcpyHostToDevice, (cudaStream_t)q));
            CK(cudaMemcpyAsync(h->mrow, h->hmrow, (size_t)Tm0 * 4, cudaMemcpyHostToDevice, (cudaStream_t)q));
            CK(cudaMemcpyAsync(h->e, h->hme, (size_t)Tm0 * D * 4, cudaMemcpyHostToDevice, (cudaStream_t)q));
            for (int lv = 1; lv < h->depth; lv++)
                CK(cudaMemcpyAsync(h->mc + lv - 1, h->hmc + lv - 1, meta_bytes(h->hmc[lv - 1]), cudaMemcpyHostToDevice, (cudaStream_t)q));
        };

        mtp_up->aux = (uint32_t)(meta_bytes(M) + (size_t)Tm0 * (D + 1) * 4);
        edge(mtp_in, mtp_up);
        Job* mtp_run = gpu(*h, K_MTP, -1, [h](cudaStream_t q) {
            if (h->mtp_rows)
                h->run(h->mtp_key(), h->mtp_rows, q, [h](cudaStream_t st) { h->mtp_layer(st); });
        });

        edge(mtp_up, mtp_run);
        chained(mtp_run, NL);
        Job* drafts = add_job(s, h->g, K_COPY, -1, 2);
        drafts->what = C_DRAFTS;
        drafts->gpu = [h](Job&, void* q) {
            if (!h->mtp_drafts)
                return;
            const size_t n = h->depth > 1 ? (size_t)LMAX * (h->depth - 1) + h->mtp_drafts : h->mtp_drafts;   // every level's
            CK(cudaMemcpyAsync(h->hdids, h->dids, n * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
            if (h->depth > 1)
                CK(cudaMemcpyAsync(h->hdprob, h->dprob, n * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
        };

        edge(mtp_run, drafts);
        Job* to_segs = add_job(s, stages[0]->cpu, K_MTP, -1);   // the drafts to their segments
        to_segs->cpu = [h, segs](Job&, int) {
            for (Seg& g : *segs) {
                if (g.mfull < 0)
                    continue;
                g.mdraft = h->hdids[g.mfull];
                g.mmore.clear();   // the chain's drafts while the draft head is sure enough of each
                for (int lv = 1; lv <= g.mchain && h->hdprob[lv * LMAX + g.mfull] >= mtp_min_p; lv++)
                    g.mmore.push_back(h->hdids[lv * LMAX + g.mfull]);
            }
        };

        edge(drafts, to_segs);
        return s;
    }
};

using Model = ModelT<Flash>;   // Qwen3.8 Flash Next's (and the other models' shared helpers: sample, space_dv, Scratch)
using Pipe = PipeT<Flash>;

}   // namespace qfn
