#pragma once
// DeepSeek V4.1 Flash (DSF, llama.cpp's deepseek41) on the runtime, with QFN's machinery (rt/qfn.h): pipeline stages
// by layer range, the hottest experts resident and the misses on the CPU, Engram rows on the IO lane, one step per
// wave of segments. The forward pass (RUNTIME.md 2.3, DeepSeek's inference/model.py):
//   R_c = E[tok] (4 copies), P = (1, 0, 0, 0);  per layer: Engram (layers 1, 14) into R, then attention and MoE, each
//   between its hyper-connection read and write. A sublayer's coefficients (pre, post, comb) come from R; its input
//   collapses R with the previous sublayer's pre (lagged one sublayer), its output y goes back as
//   R_k = post_k y + sum_j comb_jk R_j.  logits = W_out RMSNorm(sum_c P_c R_c)
//   attention: MQA of 64 heads over one 512-wide latent (K = V), rotary on its last 64 dims; each query sees its window
//   (itself and the 127 before, the layer's own latents, a ring per slot) and up to 512 compressed latents of its KV
//   source layer (layers 2-19: 2 tokens to 1, sources 2, 8, 14; 20-39: 1 to 1, source 20) picked by an indexer
//   (sources 2, 8, 14, 20, 24, 28, 32, 36; the others reuse their source's picks; 24-36 only inside the 2048 blocks of
//   8 layer 20 keeps); output through 8 grouped low-rank projections
//   MoE: 6 of 384 experts by sqrt(softplus) scores with a bias, plus a shared expert; SwiGLU clamped at 10
// The state of a slot: the window rings and the compressor's half-group tails, a few groups' (positional: a rejected
// token's rows are overwritten when it runs again); a KV page holds each source's latents and index keys of its 128
// positions.
#include "qfn.h"
#include "dsf_ops.h"
#include "../model/deepseek-v4.1-flash.h"

namespace dsf {
using fbr::Tensor;
using qfn::Chain;
using qfn::deq;
using qfn::Sampling;
using qfn::Seg;
using qfn::Seq;
using qfn::Wt;

using XCache = ExpertCacheT<NL, NE, FF, D>;

// DSpark, the package's drafter (mtp.*): SNB blocks shaped as the model's layers (window attention only, 3 of 128
// experts), a block of SBS drafts a pass; its experts in a cache of their own
constexpr int SNB = 3, SBS = DSF_SBS, SNE = DSF_SNE, SMK = DSF_SMK, SMR = DSF_SMR;
constexpr int SNOISE = 128799;   // the token of a block's rows after its first (DeepSeek's dspark_noise_token_id)
using DCache = ExpertCacheT<SNB, SNE, FF, D>;

constexpr int TMAX = MT, LMAX = MS;   // tokens, logit rows a step
constexpr int RING = DSF_RING;        // window ring rows a slot and layer
constexpr int QC = 16;                // indexer queries a pass (its score rows)
inline int& CTX = context_tokens;

// One wave's view of one pipeline stage, as qfn::Model's: layers l0 .. l1 - 1 on one GPU
struct Model {
    struct Layer {
        Wt attn_norm, ffn_norm;
        Wt hc_fn[2], hc_base[2], hc_scale[2];   // hyper-connection coefficients of the attention and of the FFN
        Wt q_a, q_norm, q_b;                    // low-rank q
        Wt kv, kv_norm;                         // the window latent
        Wt o_a, o_b;                            // grouped low-rank output
        Wt sinks;                               // per head: its softmax sink logit
        Wt ckv, cgate, cnorm;                   // KV sources: the compressor (cgate at ratio 2)
        Wt ik, ik_norm;                         // KV sources: the index keys from its latents
        Wt iq, iproj;                           // index sources: the indexer's q and head weights
        Wt router, bias, bias_vl;               // routing, its selection bias (text, image tokens)
        Wt sh_gate, sh_up, sh_down;             // shared expert
        Edit mix_edit, sh_edit, eng_edit;       // the abliteration's edits: of the attention's, the shared expert's, the Engram value's output
        Wt ekv, egate;                          // Engram layers: key | value projection, the gate's weights per copy
    };

    TensorCache& tc;
    GpuLane* g;
    CpuLane* cpu;
    XCache* xc;
    int l0 = 0, l1 = NL;
    int nslot = 1;
    int npage = 32;

    // hyperparameters and the attention's layout
    float eps = 1e-20f, heps = 1e-6f;   // RMSNorm, hyper-connections
    int iters = 20;                     // Sinkhorn iterations
    float clamp = 10, rscale = 1.5f;    // SwiGLU clamp, routing weight scale
    int ratio[NL] = {};                 // compression: 0 window only, 2 or 1 tokens a latent
    int kvsrc[NL], topsrc[NL];          // the layer whose latents / picks it reads (-1: none)
    int cand = -1;                      // the layer that picks the candidate blocks
    int eng[NL];                        // its Engram module (-1: none)
    int elayer[NG] = {};
    uint64_t emult[NG][4] = {}, eoff[NG][NGH] = {}, evs[NG][NGH] = {};   // Engram hash: multipliers, first row and rows a head
    int epad = 0;                       // the compressed id that fills n-grams before the start
    vector<int> tmap;                   // token -> compressed id

    Layer L[NL];
    Wt out_norm, out;

    // ---- device workspace (this wave's), rows of up to TMAX + 2 tokens
    float* R;               // the residual: 4 copies of D a token
    float* P;               // the collapse of the next attention (the previous FFN's pre), NB a token
    float *mixa, *mixf;     // the attention's and the FFN's coefficients, MIX a token
    float* raw;             // the coefficients' projection
    float *x, *y;           // a sublayer's input and output
    float *qr, *q, *kvw;    // q's low rank, q, the window latent
    float *o, *oa, *oa2;    // the attention's output (group-major), its groups' projections, side by side
    float *ckvb, *cgb;      // the compressor's kv and scores
    float *lat, *ikb;       // the compressed latents and their index keys
    float *iq, *iw, *isc;   // the indexer's q, head weights, score rows (QC of the context)
    int* sel;               // each query's latents (ITOP)
    uint8_t* cmask;         // each query's candidate blocks
    float* lg;              // router logits
    int* ids;
    float* wts;
    int *pos, *ng, *gslot, *goff, *rows, *tiles, *nmiss;
    float *xf, *hg, *hu, *ys;   // the FFN input, the shared expert
    float *gu, *hh, *yd, *yg;   // the resident experts
    float* e[NG] = {};          // Engram rows of its modules on this stage (NGH x ED a token)
    float* ekvb;
    float *Rg, *Pg, *xh;        // the head's rows
    float* logits = nullptr;
    float* rf;   // rotary frequencies: [0, 32) window-only layers (theta 10000), [32, 64) the others (theta 160000, YaRN)
    Meta* md;
    CuAct act{};

    // sampling candidates (last stage), as QFN's
    static constexpr int CAND_K = 256, CCAP = 2048;
    uint32_t *chist = nullptr, *csel = nullptr;
    float *cval = nullptr, *hcval = nullptr;
    int *cidx = nullptr, *ccnt = nullptr, *hcidx = nullptr, *hccnt = nullptr;

    // ---- the sequence state of nslot slots (wave 0's; strides in elements)
    void* ring = nullptr;     // [slot][layer][RING][AD], format kvt
    float* ctail = nullptr;   // [slot][ratio-2 source][kv AD | score AD]
    void* kvp = nullptr;      // per source: [page][KP / ratio][AD] then [KP / ratio][ID], format kvt
    int kvt = KV_F16;
    int sfmt = 2, n2 = 0, nbuf = 2;   // (QFN's: no recurrent state)
    size_t sR = 0, sT = 0;            // per slot: ring elements, tail floats
    vector<int> srcs;                 // the stage's KV source layers
    vector<size_t> soff;              // and their regions' offsets in kvp (elements)
    int msrc = -1;                    // a 1:1 source on an earlier stage whose pages this stage reads: a copy here (mkv),
    void* mkv = nullptr;              // its step's latents carried over (Pipe::plan); [page][KP][AD] then [KP][ID]
    float* hL = nullptr;              // pinned: those latents and index keys
    uint8_t* hC = nullptr;            // pinned: the candidate blocks
    bool has_mtp = false;             // the last stage runs the DSpark drafter (the package's mtp part)
    vector<int> dvoc;

    // ---- DSpark (the last stage): its input, the inputs of the target layers tl (the mean of their copies)
    int tl[3] = { -1, -1, -1 };
    float* sh = nullptr;   // [T][3][D]
    struct Spark {
        Wt fc, enc_norm;          // main_x = RMSNorm(fc . target rows)
        Wt out_norm;              // before the model's lm head
        Wt m1, m2, conf;          // the Markov head (token rows, bias head), the confidence head
        Layer B[SNB];
    } sp;
    DCache* dxc = nullptr;        // its experts
    void* sring = nullptr;        // each block's window latents of main_x: [slot][block][RING][AD], format kvt (as ring)
    size_t sS = 0;                // per slot (elements)
    Meta *smd = nullptr, *hsm = nullptr;   // the draft rows: SBS a drafting segment (device, pinned)
    float *sbias = nullptr, *smk = nullptr;   // the Markov head's bias rows and inputs, a drafting segment each
    float *sconf = nullptr, *hsconf = nullptr;   // [segment][SBS] confidences
    int *sdid = nullptr, *hsdid = nullptr;       // [segment][SBS + 1]: the token after the block's position, the drafts
    float* hnoise = nullptr;                     // the noise token's embedding
    int *hsids = nullptr, *hspos = nullptr;      // the blocks' CPU experts: routing staging [SNB][A2]
    float* hswts = nullptr;

    // ---- pinned host staging
    float* hR;    // the residual: the embedding, or the previous stage's
    float* hP;
    float* he[NG] = {};
    float* hxf;   // the CPU experts' input rows
    float* hyr;   // their sum (mapped: the combine reads it)
    float* hlogits = nullptr;
    float* hwts;
    int *hids, *hpos;
    Meta* hm;

    int graph_max = 16;
    GraphCache graphs;

    static constexpr int ER = 16;                      // embedding and Engram rows per work item
    static constexpr int MMA_T = 64;                   // tokens a step from which the experts run on the tensor cores
    static constexpr size_t A2 = (TMAX + 2) * TOPK;    // routing entries per layer
    static constexpr int RC = 8;                       // the CPU sum in RC column chunks

    Model(TensorCache& t, GpuLane* gl, CpuLane* c, XCache* x_, int a_, int b_, int ns) : tc(t), g(gl), cpu(c), xc(x_), l0(a_), l1(b_), nslot(ns) {
        std::fill(kvsrc, kvsrc + NL, -1);
        std::fill(topsrc, topsrc + NL, -1);
        std::fill(eng, eng + NL, -1);
        layout(t.model);
    }

    // ---- setup

    Wt w(const string& name) {
        const Tensor& t = tc.model.get(name);
        const TEntry* e = tc.find(name);
        return { e ? e->ptr : t.data, t.type, t.nb1(), (int)t.ne[0], (int)t.ne[1] };
    }

    // the attention's layout and the Engram hash from the package
    void layout(const fbr::Model& m) {
        const auto& h = m.hp;
        auto list = [&](const char* k) {
            vector<int64_t> v;
            if (h.count(k))
                for (auto& s : h.at(k))
                    v.push_back(std::stoll(s));
            return v;
        };

        const auto cr = list("deepseek41.attention.compress_ratios"), ks = list("deepseek41.attention.kv_source_layers"),
                   is = list("deepseek41.attention.indexer.source_layers");
        int lk = -1, li = -1;
        for (int l = 0; l < NL; l++) {
            ratio[l] = l < (int)cr.size() ? (int)cr[l] : 0;
            if (std::find(ks.begin(), ks.end(), l) != ks.end())
                lk = l;
            if (std::find(is.begin(), is.end(), l) != is.end())
                li = l;
            if (ratio[l]) {
                kvsrc[l] = lk;
                topsrc[l] = li;
            }
        }

        if (h.count("deepseek41.attention.indexer.candidate_source_layer"))
            cand = (int)m.hpi("deepseek41.attention.indexer.candidate_source_layer");
        const auto el = list("deepseek41.ple.layers");
        for (int i = 0; i < (int)el.size() && i < NG; i++) {
            elayer[i] = (int)el[i];
            eng[el[i]] = i;
        }

        const auto mu = list("deepseek41.ple.layer_multipliers"), of = list("deepseek41.ple.head_offsets"),
                   vs = list("deepseek41.ple.head_vocab_sizes");
        for (int i = 0; i < NG; i++) {
            for (int k = 0; k < 4 && i * 4 + k < (int)mu.size(); k++)
                emult[i][k] = (uint64_t)mu[i * 4 + k];
            for (int k = 0; k < NGH && i * NGH + k < (int)of.size(); k++) {
                eoff[i][k] = (uint64_t)of[i * NGH + k];
                evs[i][k] = (uint64_t)vs[i * NGH + k];
            }
        }
    }

    // rotary frequencies of the 32 pairs: base^(-2i / 64), with YaRN over the native 65536 positions for the
    // compressed layers (as the reference: unit magnitude)
    static void freqs(float* f, double base, bool yarn) {
        for (int i = 0; i < 32; i++)
            f[i] = (float)(1.0 / std::pow(base, 2.0 * i / RD));
        if (!yarn)
            return;

        const double orig = 65536, factor = 16;
        auto dim = [&](double rot) { return RD * std::log(orig / (rot * 2 * 3.14159265358979323846)) / (2 * std::log(base)); };
        const double lo = std::max(std::floor(dim(32)), 0.0), hi = std::min(std::ceil(dim(1)), RD - 1.0);
        for (int i = 0; i < 32; i++) {
            const double ramp = std::clamp((i - lo) / std::max(hi - lo, 1e-3), 0.0, 1.0);
            f[i] = (float)(f[i] / factor * ramp + f[i] * (1 - ramp));
        }
    }

    static auto space_dv(Space* sp) { return qfn::Model::space_dv(sp); }

    // the state's strides and this stage's KV sources
    void sizes() {
        sR = (size_t)(l1 - l0) * RING * AD;
        srcs.clear();
        soff.clear();
        size_t o = 0;
        int nt = 0;
        for (int l = l0; l < l1; l++)
            if (kvsrc[l] == l) {
                srcs.push_back(l);
                soff.push_back(o);
                o += (size_t)npage * (KP / ratio[l]) * (AD + ID);
                nt += ratio[l] == 2;
            }
        sT = (size_t)nt * 2 * AD * DSF_TG;
        sS = has_mtp && l1 == NL ? (size_t)SNB * RING * AD : 0;
        msrc = -1;
        for (int l = l0; l < l1; l++)
            if (ratio[l] && kvsrc[l] >= 0 && kvsrc[l] < l0)
                msrc = kvsrc[l];   // (1:1: DsfArch::cut_ok)
    }

    size_t page_elems() const {   // the stage's KV elements a page
        size_t n = 0;
        for (int s : srcs)
            n += (size_t)(KP / ratio[s]) * (AD + ID);
        return n + (msrc >= 0 ? (size_t)KP * (AD + ID) : 0);
    }

    template <class F> void state_buffers(F dv) {
        sizes();
        const size_t kb = kv_bytes(kvt);
        ring = dv((nslot * sR * kb + 3) / 4, "Window latents");
        ctail = dv(nslot * sT + 1, "Compressor tails");
        size_t np = 0;
        for (int s : srcs)
            np += (size_t)npage * (KP / ratio[s]) * (AD + ID);
        kvp = dv((np * kb + 3) / 4 + 1, "KV cache: compressed latents and index keys");
        if (msrc >= 0)
            mkv = dv(((size_t)npage * KP * (AD + ID) * kb + 3) / 4 + 1, "KV cache: a copy of an earlier stage's latents");
        if (sS)
            sring = dv((nslot * sS * kb + 3) / 4, "DSpark: window latents");
    }

    void share_state(const Model& w0) {
        nslot = w0.nslot;
        npage = w0.npage;
        kvt = w0.kvt;
        sizes();
        ring = w0.ring;
        ctail = w0.ctail;
        kvp = w0.kvp;
        mkv = w0.mkv;
        sring = w0.sring;
    }

    size_t state_bytes() {
        size_t n = 0;
        state_buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (1u << 20);
    }

    template <class F> void buffers(F dv) {
        const size_t T2 = TMAX + 2;
        R = dv(T2 * DR, "workspace: R");
        P = dv(T2 * NB, "workspace: P");
        mixa = dv(T2 * MIX, "workspace: mixa");
        mixf = dv(T2 * MIX, "workspace: mixf");
        raw = dv(T2 * MIX, "workspace: raw");
        x = dv(T2 * D, "workspace: x");
        y = dv(T2 * D, "workspace: y");
        qr = dv(T2 * QR, "workspace: qr");
        q = dv(T2 * AH * AD, "workspace: q");
        kvw = dv(T2 * AD, "workspace: kvw");
        o = dv(T2 * AH * AD, "workspace: o");
        oa = dv(T2 * OG * OR, "workspace: oa");
        oa2 = dv(T2 * OG * OR, "workspace: oa2");
        ckvb = dv(T2 * AD, "workspace: ckv");
        cgb = dv(T2 * AD, "workspace: cg");
        lat = dv(T2 * AD, "workspace: lat");
        ikb = dv(T2 * ID, "workspace: ik");
        iq = dv(T2 * IH * ID, "workspace: iq");
        iw = dv(T2 * IH, "workspace: iw");
        isc = dv((size_t)QC * CTX, "Indexer scores");
        sel = (int*)dv(T2 * ITOP, "workspace: sel");
        cmask = (uint8_t*)dv((T2 * (CTX / CBS) + 3) / 4, "Indexer candidate blocks");
        lg = dv(T2 * NE, "workspace: lg");
        xf = dv(T2 * D, "workspace: xf");
        hg = dv(T2 * FF, "workspace: hg");
        hu = dv(T2 * FF, "workspace: hu");
        ys = dv(T2 * D, "workspace: ys");
        for (int i = 0; i < NG; i++)
            if (elayer[i] >= l0 && elayer[i] < l1)
                e[i] = dv(T2 * NGH * ED, "workspace: Engram rows");
        ekvb = dv(T2 * (NB + 1) * D, "workspace: Engram kv");
        if (l1 == NL) {
            logits = dv((LMAX + 2) * (size_t)NV, "Logits");
            Rg = dv(LMAX * (size_t)DR, "workspace: Rg");
            Pg = dv(LMAX * (size_t)NB, "workspace: Pg");
            xh = dv(LMAX * (size_t)D, "workspace: xh");
            chist = (uint32_t*)dv(LMAX * CAND_BINS, "Sampling candidates");
            csel = (uint32_t*)dv(LMAX * 3, "Sampling candidates");
            cval = dv(LMAX * CCAP, "Sampling candidates");
            cidx = (int*)dv(LMAX * CCAP, "Sampling candidates");
            ccnt = (int*)dv(LMAX, "Sampling candidates");
            if (has_mtp) {
                sh = dv(T2 * 3 * D, "DSpark: target rows");
                smd = (Meta*)dv(sizeof(Meta) / 4, "DSpark: draft rows");
                sbias = dv(LMAX / SBS * (size_t)NV, "DSpark: Markov head");
                smk = dv(LMAX / SBS * SMR, "DSpark: Markov head");
                sconf = dv(LMAX, "DSpark: drafts");
                sdid = (int*)dv(LMAX / SBS * (SBS + 1), "DSpark: drafts");
            }
            if (chist) {
                int d0 = 0;
                CK(cudaGetDevice(&d0));
                CK(cudaSetDevice(g->device));
                CK(cudaMemset(chist, 0, (size_t)LMAX * CAND_BINS * 4));
                CK(cudaSetDevice(d0));
            }
        }

        rf = dv(64, "Rotary frequencies");
        act.q = (int8_t*)dv(T2 * (NB + 1) * D / 4, "workspace: act.q");
        act.s = dv(T2 * (NB + 1) * D / 32, "workspace: act.s");
        act.m = dv(T2 * (NB + 1) * D / 16, "workspace: act.m");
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
        tiles = (int*)dv(2 + NE + A2 / 8, "workspace: tiles");
        nmiss = (int*)dv(1, "workspace: nmiss");
        md = (Meta*)dv(sizeof(Meta) / 4, "workspace: md");
    }

    size_t vram_bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (16u << 20);
    }

    static size_t pinned_bytes(bool last) {
        const size_t T2 = TMAX + 2;
        const size_t head = last ? (LMAX + 2) * (size_t)NV + LMAX * (2 * CCAP + 1) + LMAX + LMAX / SBS * (SBS + 1) + D + 3 * A2 * SNB + sizeof(Meta) / 4 : 0;
        const size_t copy = T2 * (AD + ID) + (T2 * (CTX / CBS) + 3) / 4;   // (a stage with a copy of earlier latents)
        return (T2 * (DR + NB + D * 2 + NG * NGH * ED + 3 * TOPK * NL) + head + copy) * 4 + sizeof(Meta) + (4u << 20);
    }

    void init(Space* vram, Space* sspace, Space* pinned, const Model* share) {
        auto& m = tc.model;
        eps = (float)m.hpf("deepseek41.attention.layer_norm_rms_epsilon");
        heps = (float)m.hpf("deepseek41.hyper_connection.epsilon");
        iters = (int)m.hpi("deepseek41.hyper_connection.sinkhorn_iterations");
        rscale = (float)m.hpf("deepseek41.expert_weights_scale");
        clamp = (float)m.hpf("deepseek41.swiglu_clamp_exp");
        epad = (int)m.hpi("deepseek41.engram.pad_token_id");
        if (!share) {
            const auto& tm = m.hp.at("deepseek41.engram.token_map");
            tmap.resize(tm.size());
            for (size_t i = 0; i < tm.size(); i++)
                tmap[i] = std::stoi(tm[i]);
        } else {
            tmap = share->tmap;
        }
        epad = epad < (int)tmap.size() ? tmap[epad] : 0;

        for (int l = l0; l < l1; l++) {
            const string b = "blk." + to_string(l) + ".";
            Layer& lw = L[l];
            lw.attn_norm = w(b + "attn_norm.weight");
            lw.ffn_norm = w(b + "ffn_norm.weight");
            lw.hc_fn[0] = w(b + "hc_attn_fn.weight");
            lw.hc_base[0] = w(b + "hc_attn_base.weight");
            lw.hc_scale[0] = w(b + "hc_attn_scale.weight");
            lw.hc_fn[1] = w(b + "hc_ffn_fn.weight");
            lw.hc_base[1] = w(b + "hc_ffn_base.weight");
            lw.hc_scale[1] = w(b + "hc_ffn_scale.weight");
            lw.q_a = w(b + "attn_q_a.weight");
            lw.q_norm = w(b + "attn_q_a_norm.weight");
            lw.q_b = w(b + "attn_q_b.weight");
            lw.kv = w(b + "attn_kv.weight");
            lw.kv_norm = w(b + "attn_kv_a_norm.weight");
            lw.o_a = w(b + "attn_output_a.weight");
            lw.o_b = w(b + "attn_output_b.weight");
            lw.mix_edit = tc.edit(l, "attn");
            lw.sh_edit = tc.edit(l, "shexp");
            lw.eng_edit = tc.edit(l, "engram");
            lw.sinks = w(b + "attn_sinks.weight");
            if (kvsrc[l] == l) {
                lw.ckv = w(b + "attn_compressor_kv.weight");
                if (ratio[l] > 1)
                    lw.cgate = w(b + "attn_compressor_gate.weight");
                lw.cnorm = w(b + "attn_compressor_norm.weight");
                lw.ik = w(b + "indexer.attn_k.weight");
                lw.ik_norm = w(b + "indexer.k_norm.weight");
            }
            if (topsrc[l] == l) {
                lw.iq = w(b + "indexer.attn_q_b.weight");
                lw.iproj = w(b + "indexer.proj.weight");
            }
            lw.router = w(b + "ffn_gate_inp.weight");
            lw.bias = w(b + "exp_probs_b.bias");
            if (m.find(b + "exp_probs_b_vl.bias"))
                lw.bias_vl = w(b + "exp_probs_b_vl.bias");
            lw.sh_gate = w(b + "ffn_gate_shexp.weight");
            lw.sh_up = w(b + "ffn_up_shexp.weight");
            lw.sh_down = w(b + "ffn_down_shexp.weight");
            if (eng[l] >= 0) {
                lw.ekv = w(b + "engram_kv.weight");
                lw.egate = w(b + "engram_gate.weight");
            }
        }

        if (l1 == NL) {
            out_norm = w("output_norm.weight");
            out = w("output.weight");
        }
        if (has_mtp && l1 == NL) {   // DSpark: its blocks as layers without compressor, indexer or Engram
            sp.fc = w("mtp.fc.weight");
            sp.enc_norm = w("mtp.enc.output_norm.weight");
            sp.out_norm = w("mtp.output_norm.weight");
            sp.m1 = w("mtp.markov_w1.weight");
            sp.m2 = w("mtp.markov_w2.weight");
            sp.conf = w("mtp.conf_proj.weight");
            for (int b = 0; b < SNB; b++) {
                const string p = "mtp.blk." + to_string(b) + ".";
                Layer& lw = sp.B[b];
                lw.attn_norm = w(p + "attn_norm.weight");
                lw.ffn_norm = w(p + "ffn_norm.weight");
                lw.hc_fn[0] = w(p + "hc_attn_fn.weight");
                lw.hc_base[0] = w(p + "hc_attn_base.weight");
                lw.hc_scale[0] = w(p + "hc_attn_scale.weight");
                lw.hc_fn[1] = w(p + "hc_ffn_fn.weight");
                lw.hc_base[1] = w(p + "hc_ffn_base.weight");
                lw.hc_scale[1] = w(p + "hc_ffn_scale.weight");
                lw.q_a = w(p + "attn_q_a.weight");
                lw.q_norm = w(p + "attn_q_a_norm.weight");
                lw.q_b = w(p + "attn_q_b.weight");
                lw.kv = w(p + "attn_kv.weight");
                lw.kv_norm = w(p + "attn_kv_a_norm.weight");
                lw.o_a = w(p + "attn_output_a.weight");
                lw.o_b = w(p + "attn_output_b.weight");
                lw.sinks = w(p + "attn_sinks.weight");
                lw.router = w(p + "ffn_gate_inp.weight");
                lw.bias = w(p + "exp_probs_b.bias");
                lw.sh_gate = w(p + "ffn_gate_shexp.weight");
                lw.sh_up = w(p + "ffn_up_shexp.weight");
                lw.sh_down = w(p + "ffn_down_shexp.weight");
            }
        }

        buffers(space_dv(vram));
        if (share)
            share_state(*share);
        else
            state_buffers(space_dv(sspace));
        float f[64];
        freqs(f, m.hpf("deepseek41.rope.freq_base"), false);
        freqs(f + 32, m.hpf("deepseek41.attention.compress_rope_freq_base"), true);
        {
            int d0 = 0;
            CK(cudaGetDevice(&d0));
            CK(cudaSetDevice(g->device));
            CK(cudaMemcpy(rf, f, sizeof f, cudaMemcpyHostToDevice));
            if (sh) {
                const auto& t = m.hp.at("dflash.target_layers");
                for (int k = 0; k < 3 && k < (int)t.size(); k++)
                    tl[k] = std::stoi(t[k]);
            }
            CK(cudaSetDevice(d0));
        }

        const size_t T2 = TMAX + 2;
        auto hp = [&](size_t n, const char* label) {
            float* p = (float*)pinned->alloc(n * 4, label);
            if (!p) {
                fprintf(stderr, "pinned space full\n");
                exit(1);
            }

            return p;
        };

        hR = hp(T2 * DR, "staging: hR");
        hP = hp(T2 * NB, "staging: hP");
        if (msrc >= 0) {
            hL = hp(T2 * (AD + ID), "staging: copied latents");
            hC = (uint8_t*)hp((T2 * (CTX / CBS) + 3) / 4, "staging: candidate blocks");
        }
        for (int i = 0; i < NG; i++)
            if (elayer[i] >= l0 && elayer[i] < l1)
                he[i] = hp(T2 * NGH * ED, "staging: Engram rows");
        hxf = hp(T2 * D, "staging: hxf");
        hyr = hp(T2 * D, "staging: hyr");
        if (l1 == NL) {
            hlogits = hp((LMAX + 2) * (size_t)NV, "staging: hlogits");
            hcval = hp(LMAX * CCAP, "staging: sampling candidates");
            hcidx = (int*)hp(LMAX * CCAP, "staging: sampling candidates");
            hccnt = (int*)hp(LMAX, "staging: sampling candidates");
        }
        if (sh) {
            hsm = (Meta*)hp(sizeof(Meta) / 4, "staging: DSpark");
            hsconf = hp(LMAX, "staging: DSpark");
            hsdid = (int*)hp(LMAX / SBS * (SBS + 1), "staging: DSpark");
            hnoise = hp(D, "staging: DSpark");
            hswts = hp(A2 * SNB, "staging: DSpark");
            hsids = (int*)hp(A2 * SNB, "staging: DSpark");
            hspos = (int*)hp(A2 * SNB, "staging: DSpark");
            const Tensor& te = m.get("token_embd.weight");
            deq(te.type, te.row(SNOISE), D, hnoise);
        }
        hwts = hp(A2 * NL, "staging: hwts");
        hids = (int*)hp(A2 * NL, "staging: hids");
        hpos = (int*)hp(A2 * NL, "staging: hpos");
        hm = (Meta*)hp(sizeof(Meta) / 4, "staging: hm");
    }

    // nothing to clear: every state row is written before it is read
    void reset(int, cudaStream_t) {}

    // ---- CUDA graphs: keys layer * 8 + job (0 attention, 1 route, 2 experts, 3 combine, 4 Engram), the head NL * 8

    void clear_graphs() { graphs.clear(); }

    void run(int key, int T, cudaStream_t st, const function<void(cudaStream_t)>& f) {
        if (T > graph_max) {
            f(st);
            return;
        }

        graphs.run((uint64_t)key << 16 | T, st, f, key % 1024);
    }

    void prepare_graphs(int T, cudaStream_t st) {
        graphs.preparing = true;
        for (int l = l0; l < l1; l++) {
            run(l * 8, T, st, [&](cudaStream_t q) { mixer(l, T, q); });
            run(l * 8 + 1, T, st, [&](cudaStream_t q) { route(l, T, q); });
            run(l * 8 + 3, T, st, [&](cudaStream_t q) { combine(l, T, q); });
            if (!xc->L[l].ex.empty())
                run(l * 8 + 2, T, st, [&](cudaStream_t q) { moe(l, T, q); });
            if (eng[l] >= 0)
                run(l * 8 + 4, T, st, [&](cudaStream_t q) { engram(l, T, q); });
        }

        if (l1 == NL && T <= LMAX) {
            run(NL * 8, T, st, [&](cudaStream_t q) { head(T, q); });
            run(NL * 8 + 6, T, st, [&](cudaStream_t q) { head_cand(T, q); });
        }

        graphs.preparing = false;
    }

    // ---- GPU pieces

    // Y[M][N] = X[M][K] W^T: float weights by op_gemvf (bf16 decode sizes op_gemvb), quantized ones by fbcu
    void gemm(const Wt& wt, const float* X, float* Y, int M, cudaStream_t st, const Wt* prev = nullptr) {
        if (wt.type == fb::T_BF16 && op_gemvb(wt.p, wt.N, Y, nullptr, 0, nullptr, X, M, wt.K, st))
            return;
        if (wt.type == fb::T_F32 || wt.type == fb::T_F16 || wt.type == fb::T_BF16) {
            op_gemvf(wt.p, wt.type == fb::T_F32 ? 0 : wt.type == fb::T_F16 ? 1 : 2, X, Y, M, wt.N, wt.K, st);
            return;
        }

        const auto fl = [](int t) { return t == fb::T_F32 || t == fb::T_F16 || t == fb::T_BF16; };
        if (!prev || fl(prev->type) || prev->K != wt.K || cu_act(prev->type) != cu_act(wt.type))
            cu_quant(wt.type, X, M, wt.K, act);   // every K is a multiple of 256
        const bool gemv = M <= 8 || (M <= 16 && wt.N <= 16384) || (M <= 32 && wt.N <= 4096);
        cu_gemm(wt.type, wt.p, wt.ld, act, Y, M, wt.N, wt.K, gemv ? CU_GEMV : CU_MMA);
    }

    // the KV pages of source layer s (this stage's, or its copy of an earlier stage's)
    void* pages(int s) const {
        for (size_t i = 0; i < srcs.size(); i++)
            if (srcs[i] == s)
                return (uint8_t*)kvp + soff[i] * kv_bytes(kvt);
        return s == msrc ? mkv : nullptr;
    }

    // the copy's latents of the step's rows (lat, ikb: from the stage that computed them)
    void copy_put(int T, cudaStream_t st) { dsf_latent_put(lat, ikb, mkv, kvt, 1, T, md, st); }

    float* tail(int s) const {   // ratio 2 source s's compressor tails
        size_t i = 0;
        for (int k : srcs) {
            if (k == s)
                return ctail + i * 2 * AD * DSF_TG;
            i += ratio[k] == 2;
        }
        return nullptr;
    }

    // layer l's attention between its hyper-connection read and write
    void mixer(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        for (int k = 0; k < 3; k++)
            if (sh && l == tl[k])   // DSpark's input: this layer's input, the mean of its copies (graphs: kernels only)
                dsf_hc_mean(R, sh + (size_t)k * D, 3 * D, T, st);
        gemm(lw.hc_fn[0], R, raw, T, st);
        dsf_hc_mix(raw, R, (const float*)lw.hc_scale[0].p, (const float*)lw.hc_base[0].p, eps, heps, iters, mixa, T, st);
        dsf_hc_pre(R, P, NB, (const float*)lw.attn_norm.p, x, eps, T, st);
        attention(l, T, st);
        dsf_hc_post(R, y, mixa, nullptr, T, st);
    }

    // only what layer l's later steps read of these positions: its window latents and its compressor's latents (the
    // decoder's KV source in a prompt chunk far from its end, Pipe::plan)
    void latents(int l, int T, cudaStream_t st) {
        dsf_hc_pre(R, P, NB, (const float*)L[l].attn_norm.p, x, eps, T, st);
        attention(l, T, st, true);
    }

    void attention(int l, int T, cudaStream_t st, bool only_latents = false) {
        Layer& lw = L[l];
        const float* fr = rf + (ratio[l] ? 32 : 0);
        if (!only_latents) {
            gemm(lw.q_a, x, qr, T, st);
            op_rms(qr, QR, qr, QR, (const float*)lw.q_norm.p, 1, T, QR, eps, st);
            gemm(lw.q_b, qr, q, T, st);
            dsf_rope(q, T, AH, AD, (size_t)AH * AD, fr, md, 0, false, false, st);
        }
        gemm(lw.kv, x, kvw, T, st);
        op_rms(kvw, AD, kvw, AD, (const float*)lw.kv_norm.p, 1, T, AD, eps, st);
        dsf_rope(kvw, T, 1, AD, AD, fr, md, 0, false, false, st);
        void* rl = (uint8_t*)ring + (size_t)(l - l0) * RING * AD * kv_bytes(kvt);
        dsf_ring_put(kvw, rl, sR, kvt, T, md, st);

        const int r = ratio[l];
        const void* pg = r ? pages(kvsrc[l]) : nullptr;
        if (r && kvsrc[l] == l) {   // the compressor: the latents of the groups this step completes, and their index keys
            float* tl = tail(l);
            gemm(lw.ckv, x, ckvb, T, st);
            if (r > 1)
                gemm(lw.cgate, x, cgb, T, st);
            dsf_compress(ckvb, cgb, r, tl, sT, (const float*)lw.cnorm.p, eps, lat, T, md, st);
            if (r > 1)
                dsf_tail(ckvb, cgb, tl, sT, T, md, st);
            gemm(lw.ik, lat, ikb, T, st);
            op_rms(ikb, ID, ikb, ID, (const float*)lw.ik_norm.p, 1, T, ID, eps, st);
            dsf_rope(ikb, T, 1, ID, ID, fr, md, r - 1, false, false, st);
            dsf_rope(lat, T, 1, AD, AD, fr, md, r - 1, false, false, st);
            dsf_latent_put(lat, ikb, (void*)pg, kvt, r, T, md, st);
        }

        if (only_latents)
            return;
        if (r && topsrc[l] == l) {   // the indexer: each query's latents (the layers after reuse them)
            gemm(lw.iq, qr, iq, T, st);
            dsf_rope(iq, T, IH, ID, (size_t)IH * ID, fr, md, 0, false, false, st);
            gemm(lw.iproj, x, iw, T, st);
            const int cap = CTX / r;
            const bool masked = cand >= 0 && l > cand && ratio[cand] == r;
            for (int t0 = 0; t0 < T; t0 += QC) {
                const int nq = std::min(QC, T - t0);
                dsf_idx_score(iq, iw, pg, kvt, r, isc, cap, masked ? cmask : nullptr, t0, nq, md, st);
                if (l == cand)
                    dsf_cand(isc, cap, r, cmask, t0, nq, md, st);
                dsf_idx_top(isc, cap, r, sel, t0, nq, md, st);
            }
        }

        dsf_attn(q, rl, sR, pg, r, r ? sel : nullptr, kvt, (const float*)lw.sinks.p, o, T, md, st);
        dsf_rope(o, T, AH, AD, 0, fr, md, 0, true, true, st);
        for (int gi = 0; gi < OG; gi++) {   // block diagonal: each group of 8 heads through its own rows
            Wt wg = lw.o_a;
            wg.p += (size_t)gi * OR * wg.ld;
            wg.N = OR;
            gemm(wg, o + (size_t)gi * T * OG * AD, oa + (size_t)gi * T * OR, T, st);
        }
        dsf_group_cat(oa, oa2, T, OR, st);
        gemm(lw.o_b, oa2, y, T, st);
        op_edit(y, D, lw.mix_edit, T, D, st);
    }

    // layer l's FFN up to the experts: its coefficients, its input (the attention's pre), routing, the shared expert
    void route(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        gemm(lw.hc_fn[1], R, raw, T, st);
        dsf_hc_mix(raw, R, (const float*)lw.hc_scale[1].p, (const float*)lw.hc_base[1].p, eps, heps, iters, mixf, T, st);
        dsf_hc_pre(R, mixa, MIX, (const float*)lw.ffn_norm.p, xf, eps, T, st);
        gemm(lw.router, xf, lg, T, st);
        dsf_route(lg, (const float*)lw.bias.p, (const float*)lw.bias_vl.p, rscale, T, ids, wts, xc->L[l].dslot, ng, gslot, goff, rows, pos,
                  nmiss, md, st);
        gemm(lw.sh_gate, xf, hg, T, st);
        gemm(lw.sh_up, xf, hu, T, st, &lw.sh_gate);
        dsf_swiglu(hg, hu, (size_t)T * FF, clamp, st);
        gemm(lw.sh_down, hg, ys, T, st);
        op_edit(ys, D, lw.sh_edit, T, D, st);
    }

    void moe(int l, int T, cudaStream_t st) {
        const XCache::Layer& xl = xc->L[l];
        const int A = T * TOPK, gmax = std::min({ A, (int)xl.ex.size(), NE });
        const uint8_t* wd = xl.slab + 2 * FF * xl.ldg;
        // many rows an expert: each expert's weights read once, on the tensor cores; MXFP4's not (no faster at a
        // prompt step's 4 rows an expert)
        const bool mg = T >= MMA_T && xl.tg != fb::T_MXFP4, md = T >= MMA_T && xl.td != fb::T_MXFP4;
        cu_quant(xl.tg, xf, T, D, act, mg ? CU_GROUPED : CU_AUTO);
        if (mg) {
            cu_mma_tiles(xl.tg, D, ng, goff, gmax, tiles);
            cu_mma_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, tiles, gslot, goff, rows, gmax, A, act, gu, 2 * FF, D);
        } else
            cu_gemv_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, act, gu, 2 * FF, D);
        dsf_swiglu_rows(gu, hh, A, clamp, st);
        cu_quant(xl.td, hh, A, FF, act, md ? CU_GROUPED : CU_AUTO);
        if (md && (!mg || cu_fp4(xl.td, FF) != cu_fp4(xl.tg, D)))
            cu_mma_tiles(xl.td, FF, ng, goff, gmax, tiles);
        if (md)
            cu_mma_grouped(xl.td, wd, xl.ldd, xl.bytes, tiles, gslot, goff, nullptr, gmax, A, act, yd, D, FF);
        else
            cu_gemv_grouped(xl.td, wd, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, act, yd, D, FF);
        dsf_moe_gather(yd, pos, wts, yg, T, st);
    }

    void combine(int l, int T, cudaStream_t st) {
        dsf_combine(R, P, mixf, !xc->L[l].ex.empty() ? yg : nullptr, hyr, nmiss, ys, T, st);
        // FB_DSF_DUMP=<prefix> (with --graphs 0): each step's residual after layer l into <prefix>.<T>.<l>.f32, for
        // tool/dsf_ref.py --dump
        static const char* dump = getenv("FB_DSF_DUMP");
        if (dump && T > graph_max) {
            vector<float> h((size_t)T * DR);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h.data(), R, h.size() * 4, cudaMemcpyDeviceToHost));
            if (FILE* f = fopen((string(dump) + "." + to_string(T) + "." + to_string(l) + ".f32").c_str(), "wb")) {
                fwrite(h.data(), 4, h.size(), f);
                fclose(f);
            }
        }
    }

    // ---- DSpark (RUNTIME.md 2.3): its window latents of the step's rows, every one (a rejected row's are overwritten
    // before any block reads them); then the blocks of drafts over spark rows (smd), each block as a layer
    void* spark_ring(int b) const { return (uint8_t*)sring + (size_t)b * RING * AD * kv_bytes(kvt); }

    void spark_seed(int T, cudaStream_t st) {
        gemm(sp.fc, sh, x, T, st);
        op_rms(x, D, x, D, (const float*)sp.enc_norm.p, 1, T, D, eps, st);
        for (int b = 0; b < SNB; b++) {
            const Layer& lw = sp.B[b];
            gemm(lw.kv, x, kvw, T, st);
            op_rms(kvw, AD, kvw, AD, (const float*)lw.kv_norm.p, 1, T, AD, eps, st);
            dsf_rope(kvw, T, 1, AD, AD, rf, md, 0, false, false, st);
            dsf_ring_put(kvw, spark_ring(b), sS, kvt, T, md, st);
        }
    }

    // block b's attention between its hyper-connection read and write: over its window of target latents and the
    // block's own rows
    void spark_mixer(int b, int n, cudaStream_t st) {
        Layer& lw = sp.B[b];
        gemm(lw.hc_fn[0], R, raw, n, st);
        dsf_hc_mix(raw, R, (const float*)lw.hc_scale[0].p, (const float*)lw.hc_base[0].p, eps, heps, iters, mixa, n, st);
        dsf_hc_pre(R, P, NB, (const float*)lw.attn_norm.p, x, eps, n, st);
        gemm(lw.q_a, x, qr, n, st);
        op_rms(qr, QR, qr, QR, (const float*)lw.q_norm.p, 1, n, QR, eps, st);
        gemm(lw.q_b, qr, q, n, st);
        dsf_rope(q, n, AH, AD, (size_t)AH * AD, rf, smd, 0, false, false, st);
        gemm(lw.kv, x, kvw, n, st);
        op_rms(kvw, AD, kvw, AD, (const float*)lw.kv_norm.p, 1, n, AD, eps, st);
        dsf_rope(kvw, n, 1, AD, AD, rf, smd, 0, false, false, st);
        dsf_spark_attn(q, spark_ring(b), sS, kvt, kvw, (const float*)lw.sinks.p, o, n, smd, st);
        dsf_rope(o, n, AH, AD, 0, rf, smd, 0, true, true, st);
        for (int gi = 0; gi < OG; gi++) {
            Wt wg = lw.o_a;
            wg.p += (size_t)gi * OR * wg.ld;
            wg.N = OR;
            gemm(wg, o + (size_t)gi * n * OG * AD, oa + (size_t)gi * n * OR, n, st);
        }
        dsf_group_cat(oa, oa2, n, OR, st);
        gemm(lw.o_b, oa2, y, n, st);
        dsf_hc_post(R, y, mixa, nullptr, n, st);
    }

    void spark_route(int b, int n, cudaStream_t st) {
        Layer& lw = sp.B[b];
        gemm(lw.hc_fn[1], R, raw, n, st);
        dsf_hc_mix(raw, R, (const float*)lw.hc_scale[1].p, (const float*)lw.hc_base[1].p, eps, heps, iters, mixf, n, st);
        dsf_hc_pre(R, mixa, MIX, (const float*)lw.ffn_norm.p, xf, eps, n, st);
        gemm(lw.router, xf, lg, n, st);
        dsf_spark_route(lg, (const float*)lw.bias.p, rscale, n, ids, wts, dxc->L[b].dslot, ng, gslot, goff, rows, pos, nmiss, smd, st);
        gemm(lw.sh_gate, xf, hg, n, st);
        gemm(lw.sh_up, xf, hu, n, st, &lw.sh_gate);
        dsf_swiglu(hg, hu, (size_t)n * FF, clamp, st);
        gemm(lw.sh_down, hg, ys, n, st);
    }

    void spark_moe(int b, int n, cudaStream_t st) {
        const DCache::Layer& xl = dxc->L[b];
        const int A = n * SMK, gmax = std::min({ A, (int)xl.ex.size(), SNE });
        cu_quant(xl.tg, xf, n, D, act);
        cu_gemv_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, act, gu, 2 * FF, D);
        dsf_swiglu_rows(gu, hh, A, clamp, st);
        cu_quant(xl.td, hh, A, FF, act);
        cu_gemv_grouped(xl.td, xl.slab + 2 * FF * xl.ldg, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, act, yd, D, FF);
        dsf_spark_gather(yd, pos, wts, yg, n, st);
    }

    void spark_combine(int b, int n, cudaStream_t st) { dsf_combine(R, P, mixf, !dxc->L[b].ex.empty() ? yg : nullptr, hyr, nmiss, ys, n, st); }

    // the blocks' collapse (xc, in y) through the drafter's norm and the model's lm head, then the Markov head's chain
    // over the n / SBS drafting segments: their drafts and confidences in sdid, sconf
    void spark_head(int n, cudaStream_t st) {
        const int nd = n / SBS;
        dsf_hc_pre(R, P, NB, nullptr, y, eps, n, st);
        op_rms(y, D, xh, D, (const float*)sp.out_norm.p, 1, n, D, eps, st);
        gemm(out, xh, logits, n, st);
        for (int i = 0; i < SBS; i++) {
            dsf_spark_embed(sp.m1.p, sp.m1.type == fb::T_F16, sdid, i, smk, nd, st);
            gemm(sp.m2, smk, sbias, nd, st);
            dsf_spark_pick(logits, sbias, y, smk, (const float*)sp.conf.p, i, sdid, sconf, NV, nd, st);
        }
    }

    // the draft rows of the segments ds (each sampled; on the CPU, after sampling): a block after the segment's last
    // kept token s, positions s + 1 .. s + SBS, the first that token's sample and the rest noise, into hsm, hR / hP and
    // hsdid; returns the rows
    int spark_plan(vector<Seg>& sg, const vector<int>& ds) {
        const Tensor& te = tc.model.get("token_embd.weight");
        Meta& M = *hsm;
        meta_init(M);
        int t = 0;
        for (int g = 0; g < (int)ds.size(); g++) {
            const Seg& sq = sg[ds[g]];
            const int kept = sq.draft >= 0 ? sq.acc : (int)sq.tok.size();
            const int s = sq.p0 + kept - 1, next = sq.draft >= 0 ? sq.outs.back() : sq.out;
            M.s0[g] = t;
            M.sn[g] = SBS;
            M.sslot[g] = sq.sq->slot;
            hsdid[g * (SBS + 1)] = next;
            for (int i = 0; i < SBS; i++, t++) {
                M.pos[t] = M.rp[t][0] = s + 1 + i;
                M.rp[t][1] = M.rp[t][2] = 0;
                M.slot[t] = sq.sq->slot;
                M.tseg[t] = g;
                float* r = hR + (size_t)t * DR;
                if (i)
                    memcpy(r, hnoise, D * 4);
                else
                    deq(te.type, te.row(next), D, r);
                for (int c = 1; c < NB; c++)
                    memcpy(r + c * D, r, D * 4);
                float* p = hP + (size_t)t * NB;
                p[0] = 1;
                p[1] = p[2] = p[3] = 0;
            }
        }

        M.T = t;
        M.nseg = (int)ds.size();
        return t;
    }

    // FB_DSPARK_DUMP=<file>: each step's DSpark rows appended (int32 position, token, slot, then 3 x 5120 f32), for
    // tool/dspark_ref.py
    void spark_dump(const char* path, const int* tok, int T) {
        vector<float> h((size_t)T * 3 * D);
        int d0 = 0;
        CK(cudaGetDevice(&d0));
        CK(cudaSetDevice(g->device));
        CK(cudaMemcpy(h.data(), sh, h.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(d0));
        if (FILE* f = fopen(path, "ab")) {
            for (int t = 0; t < T; t++) {
                const int32_t r[3] = { hm->pos[t], tok[t], hm->slot[t] };
                fwrite(r, 4, 3, f);
                fwrite(h.data() + (size_t)t * 3 * D, 4, 3 * D, f);
            }
            fclose(f);
        }
    }

    void engram(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        gemm(lw.ekv, e[eng[l]], ekvb, T, st);
        op_edit(ekvb + NB * D, (NB + 1) * D, lw.eng_edit, T, D, st);
        dsf_engram(R, ekvb, (const float*)lw.egate.p, eps, T, md, st);
    }

    void head(int nlog, cudaStream_t st) {
        op_gather_rows(R, DR, nlog, Rg, md, st);
        op_gather_rows(P, NB, nlog, Pg, md, st);
        dsf_hc_pre(Rg, Pg, NB, (const float*)out_norm.p, xh, eps, nlog, st);
        gemm(out, xh, logits, nlog, st);
    }

    void head_cand(int nlog, cudaStream_t st) {
        head(nlog, st);
        op_sample_cand(logits, nlog, NV, CAND_K, chist, csel, CCAP, cval, cidx, ccnt, st);
    }

    // as qfn::Model::sample_cand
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

        const float* v = hcval + (size_t)r * CCAP;
        const int* t = hcidx + (size_t)r * CCAP;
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

    // as qfn::Model::sample, over this vocabulary
    static int sample(const float* lo, const Sampling& sp, std::mt19937& rng) {
        if (sp.temp <= 0)
            return g_glue.argmax(lo, NV);

        int k = sp.top_k > 0 ? std::min(sp.top_k, NV) : NV;
        auto better = [&](int i, int j) { return lo[i] > lo[j] || (lo[i] == lo[j] && i < j); };
        thread_local vector<int> idx(NV);
        if (k <= 256) {
            k = g_glue.topk(lo, NV, k, idx.data());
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
        int n = 0;
        while (n < k) {
            acc += p[n++] / sum;
            if (acc >= sp.top_p)
                break;
        }

        std::discrete_distribution<int> dist(p.begin(), p.begin() + n);
        return idx[dist(rng)];
    }

    // ---- CPU pieces

    // the step's token rows t0 .. t1 - 1 into hR (every copy) and hP (copy 0)
    void embed(const int* tok, const float* const* img, int t0, int t1) {
        const Tensor& t = tc.model.get("token_embd.weight");
        for (int i = t0; i < t1; i++) {
            float* r = hR + (size_t)i * DR;
            if (img[i])
                memcpy(r, img[i], D * 4);
            else
                deq(t.type, t.row(tok[i]), D, r);
            for (int c = 1; c < NB; c++)
                memcpy(r + c * D, r, D * 4);
            float* p = hP + (size_t)i * NB;
            p[0] = 1;
            p[1] = p[2] = p[3] = 0;
        }
    }

    // Engram module ei's rows of a segment's tokens t0 .. t1 - 1 into he[ei] rows row0 + t, through the row cache (the
    // misses read together). The token's compressed id and the 3 before it hash the 2-, 3- and 4-grams ending there,
    // 8 heads each; the sequence start or an image token cuts the window (padding); image tokens get no rows
    void ngram_rows(const Seg& sg, int row0, int t0, int t1, int ei) {
        const Tensor& tab = tc.model.get("per_layer_token_embd.weight");
        const int p0 = sg.p0;
        const size_t rb = tab.nb1();
        auto at = [&](int p) { return p < p0 ? sg.prev[p0 - 1 - p] : sg.tok[p - p0]; };
        auto dead = [&](int p) { return p < 0 || sg.sq->erow(p) != nullptr || at(p) < 0 || at(p) >= (int)tmap.size(); };

        thread_local vector<uint8_t> buf;
        thread_local vector<uint64_t> idx;
        thread_local vector<fio::Req> miss;
        thread_local vector<int> where;   // per row of buf: its token row and head (-1: none)
        buf.resize((size_t)(t1 - t0) * NGH * rb);
        idx.resize((size_t)(t1 - t0) * NGH);
        where.assign((size_t)(t1 - t0) * NGH, -1);
        miss.clear();
        for (int t = t0; t < t1; t++) {
            const int p = p0 + t;
            float* er = he[ei] + (size_t)(row0 + t) * NGH * ED;
            if (sg.sq->erow(p)) {
                memset(er, 0, (size_t)NGH * ED * 4);
                continue;
            }

            uint64_t tk[4];
            bool blocked = false;
            for (int s = 0; s < 4; s++) {
                blocked = blocked || dead(p - s);
                tk[s] = blocked ? (uint64_t)epad : (uint64_t)tmap[at(p - s)];
            }

            uint64_t roll = tk[0] * emult[ei][0];
            for (int n = 1; n < 4; n++) {
                roll ^= tk[n] * emult[ei][n];
                for (int h = 0; h < 8; h++) {
                    const int c = (n - 1) * 8 + h, k = (t - t0) * NGH + c;
                    const uint64_t i = eoff[ei][c] + roll % evs[ei][c];
                    uint8_t* r = &buf[(size_t)k * rb];
                    idx[k] = i;
                    where[k] = k;
                    if (!tc.ngram.get(i, r))
                        miss.push_back({ tab.f.get(), tab.pos((size_t)i * rb), rb, r });
                }
            }
        }

        if (!miss.empty() && !fio::read_batch(miss.data(), (int)miss.size())) {
            fprintf(stderr, "cannot read %s\n", tab.path.c_str());
            exit(1);
        }

        for (auto& r : miss)
            tc.ngram.put(idx[((uint8_t*)r.dst - buf.data()) / rb], (const uint8_t*)r.dst);
        for (size_t k = 0; k < where.size(); k++)
            if (where[k] >= 0)
                deq(tab.type, &buf[k * rb], ED, he[ei] + (size_t)(row0 + t0) * NGH * ED + k * ED);
    }

    // the CPU experts, as qfn::Model's
    using Scratch = qfn::Model::Scratch;

    struct Moe {
        vector<vector<pair<int, float>>> rows;
        vector<int> used, u0, ord;
        vector<float*> xe, h, out;
        Scratch buf;
        int C = 1;
        vector<fio::BlobLru::Blob> w;
        vector<vector<int>> reads;   // per CPU domain: the experts its DRAM cache misses
        vector<vector<int>> hits;    // and those it holds
        vector<Job*> after;          // a missed expert's gate / up, released by its read
        std::once_flag once;
        vector<Job*> down;
        atomic<int> columns[RC]{};
    };

    // (c: the model's cache, or DSpark's: its blocks as layers)
    template <class C> const uint8_t* bundle(C* c, Moe& mo, int l, int ui) {
        if (c->full)
            return c->preloaded(l, mo.used[ui]);
        return mo.w[ui]->data();
    }

    void routing(Moe& mo, int l, int T, int workers, bool tail) {
        routing(xc, mo, l, TOPK, hids + l * A2, hpos + l * A2, hwts + l * A2, T, workers, tail);
    }

    // layer l's routing of T tokens, K experts each (rid, rpos, rwts: from the GPU): the misses' rows by expert
    template <class C>
    void routing(C* c, Moe& mo, int l, int K, const int* rid, const int* rpos, const float* rwts, int T, int workers, bool tail = false) {
        constexpr int E = C::NE;
        mo.rows.resize(E);
        int hit = 0;
        for (int i = 0; i < T * K; i++) {
            c->cnt[l * E + rid[i]].fetch_add(1, std::memory_order_relaxed);
            if (rpos[i] < 0)
                mo.rows[rid[i]].push_back({ i / K, rwts[i] });
            else
                hit++;
        }

        c->n_hit += hit;
        c->n_all += T * K;
        c->recent(l, rid, T * K, T);
        if (tail && c->skip_tail(mo.rows, rid, rpos, rwts, T, K))
            memset(hyr, 0, (size_t)T * D * 4);

        const int nd = (int)c->dram.size();
        for (int d = 0; d < nd; d++) {
            mo.u0.push_back((int)mo.used.size());
            for (int i = d; i < E; i += nd)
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

        // few misses: each expert's rows in chunks over the workers, up to 16 (whole panels of 64 columns each, as the CPU
        // GEMM writes them: span)
        mo.C = std::clamp(workers / std::max(n, 1), 1, 16);

        mo.xe.resize(n);
        mo.h.resize(n);
        mo.out.resize(n);
        mo.w.resize(n);
        size_t Rn = 0;
        for (int e : mo.used)
            Rn += mo.rows[e].size();
        float* f = Rn ? mo.buf.get(Rn * (2 * D + FF)) : nullptr;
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

    // the first column of chunk k of C over w columns (whole panels of 64), and the chunk of column x
    static int span(int w, int C, int k) { return (int)((int64_t)(w / 64) * k / C) * 64; }
    static int chunk_of(int w, int C, int x) {
        int k = 0;
        while (k + 1 < C && span(w, C, k + 1) <= x)
            k++;
        return k;
    }

    template <class C> void expert_gu(C* c, int l, Moe& mo, int item) {
        const auto& xl = c->L[l];
        const int ui = item / mo.C;
        const int r0 = span(FF, mo.C, item % mo.C), n = span(FF, mo.C, item % mo.C + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(c, mo, l, ui);
        vector<float> gate((size_t)M * n), up((size_t)M * n);
        cpu_gemm(xl.tg, b + r0 * xl.ldg, xl.ldg, mo.xe[ui], M, D, gate.data(), n);
        cpu_gemm(xl.tg, b + (FF + r0) * xl.ldg, xl.ldg, mo.xe[ui], M, D, up.data(), n);
        for (int i = 0; i < M; i++) {
            float* h = mo.h[ui] + (size_t)i * FF + r0;
            const float *gr = gate.data() + (size_t)i * n, *ur = up.data() + (size_t)i * n;
            for (int k = 0; k < n; k++) {
                const float gv = std::min(gr[k], clamp), uv = std::clamp(ur[k], -clamp, clamp);
                h[k] = qfn::silu(gv) * uv;
            }
        }
    }

    template <class C> void expert_down(C* c, int l, Moe& mo, int item) {
        const auto& xl = c->L[l];
        const int ui = item / mo.C;
        const int r0 = span(D, mo.C, item % mo.C), n = span(D, mo.C, item % mo.C + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(c, mo, l, ui);
        vector<float> o((size_t)M * n);
        cpu_gemm(xl.td, b + 2 * FF * xl.ldg + r0 * xl.ldd, xl.ldd, mo.h[ui], M, FF, o.data(), n);
        for (int i = 0; i < M; i++)
            memcpy(mo.out[ui] + (size_t)i * D + r0, o.data() + (size_t)i * n, n * 4);
    }

    void reduce(Moe& mo, int T, int item) {
        const int c0 = item * (D / RC), n = D / RC;
        auto row = [&](int t) { return hyr + (size_t)t * D + c0; };
        for (int t = 0; t < T; t++)
            memset(row(t), 0, n * 4);
        for (int k : mo.ord) {
            auto& r = mo.rows[mo.used[k]];
            for (size_t i = 0; i < r.size(); i++)
                g_glue.axpy(row(r[i].first), mo.out[k] + i * D + c0, r[i].second, n);
        }
    }

    void reduce_ready(Moe& mo, int T, int item) {
        const int c0 = span(D, mo.C, item % mo.C), c1 = span(D, mo.C, item % mo.C + 1);
        for (int c = c0 / (D / RC); c <= (c1 - 1) / (D / RC); c++)
            if (mo.columns[c].fetch_sub(1) == 1)
                reduce(mo, T, c);
    }

    // ---- snapshots (rt/kvstore.h), in layer order so they restore under any split: a slot's window rings and
    // compressor tails; a page's latents and index keys of each source

    template <class Stages> static size_t snap_state(Stages& st0, int slot, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t kb = kv_bytes(st0[0]->kvt), lr = (size_t)RING * AD * kb, tb = 2 * AD * 4 * DSF_TG;
        int nt = 0;   // ratio-2 sources before each stage
        size_t n = NL * lr;
        for (int l = 0; l < NL; l++)
            n += st0[0]->kvsrc[l] == l && st0[0]->ratio[l] == 2 ? tb : 0;
        for (auto* m : st0) {
            if (ps) {
                ps->push_back({ m->g->device, (uint8_t*)m->ring + slot * m->sR * kb, m->sR * kb, h + m->l0 * lr });
                if (m->sT)
                    ps->push_back({ m->g->device, (uint8_t*)(m->ctail + slot * m->sT), m->sT * 4, h + NL * lr + nt * tb });
            }
            nt += (int)(m->sT / (2 * AD * DSF_TG));
        }

        for (auto* m : st0)   // DSpark's window latents
            if (m->sring) {
                if (ps)
                    ps->push_back({ m->g->device, (uint8_t*)m->sring + slot * m->sS * kb, m->sS * kb, h + n });
                n += m->sS * kb;
            }
        return n;
    }

    template <class Stages> static size_t snap_page(Stages& st0, int page, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t kb = kv_bytes(st0[0]->kvt);
        size_t o = 0, at[NL] = {};
        for (auto* m : st0)
            for (size_t i = 0; i < m->srcs.size(); i++) {
                const size_t n = (size_t)(KP / m->ratio[m->srcs[i]]) * (AD + ID) * kb;
                if (ps)
                    ps->push_back({ m->g->device, (uint8_t*)m->kvp + (m->soff[i] * kb + page * n), n, h + o });
                at[m->srcs[i]] = o;
                o += n;
            }
        for (auto* m : st0)   // a copy of a source's pages: the same bytes (restored into both)
            if (m->msrc >= 0 && ps) {
                const size_t n = (size_t)KP * (AD + ID) * kb;
                ps->push_back({ m->g->device, (uint8_t*)m->mkv + page * n, n, h + at[m->msrc] });
            }
        return o;
    }
};

// one wave: the stages in layer order
struct Pipe {
    vector<Model*> stages;
    int wave = 0;
    int residual = 0;

    Model& at(int l) {
        for (Model* m : stages)
            if (l < m->l1)
                return *m;
        return *stages.back();
    }

    Model& last() { return *stages.back(); }

    // the CPU experts of layer l of cache xc (the model's, or DSpark's: its jobs tagged as layer tag), as
    // qfn::Pipe::cpu_experts
    template <class C>
    Job* cpu_experts(Step* s, Model* m, C* xc, const shared_ptr<Model::Moe>& mo, int l, int T, Job* ready, function<void()> route, int tag) {
        constexpr int NE = C::NE;
        Job* sum = add_job(s, m->cpu, K_COMBINE, tag);
        sum->prep = [mo](Job& j) {
            mo->w.clear();
            j.items = mo->used.empty() || mo->C > 1 ? 0 : Model::RC;
        };

        sum->cpu = [m, mo, T](Job&, int i) { m->reduce(*mo, T, i); };
        auto gate_up = [m, xc, mo, l](int item) {   // chunk item % C of expert item / C (C 1: its down rows too)
            m->expert_gu(xc, l, *mo, item);
            if (mo->C == 1)
                m->expert_down(xc, l, *mo, item);
            else
                release(mo->down[item / mo->C]);
        };

        // per CPU domain: the experts in its DRAM cache start at once (gu, released by rd's prep), each missed one when
        // its read is done, so the reads overlap the CPU's work
        for (int d = 0; d < (int)xc->lane.size(); d++) {
            Job* gu = add_job(s, xc->lane[d], K_EXPERTS, tag);
            gu->wait = 1;
            gu->deps.push_back(ready);   // (for the hop statistics)
            gu->prep = [mo, d](Job& j) { j.items = (int)mo->hits[d].size() * mo->C; };
            gu->cpu = [mo, d, gate_up](Job&, int i) { gate_up(mo->hits[d][i / mo->C] * mo->C + i % mo->C); };
            edge(gu, sum);

            Job* rd = add_job(s, xc->io, K_LOAD, tag);
            rd->prep = [=](Job& j) {
                std::call_once(mo->once, [&] {
                    route();
                    mo->reads.resize(xc->lane.size());
                    mo->hits.resize(xc->lane.size());
                    mo->after.resize(mo->used.size());
                    if (!mo->used.empty()) {
                        const uint64_t t = now_ns();
                        xc->n_miss += mo->used.size();
                        if (g_tel.xrow >= 0)
                            g_tel.emit({ t, t, s->id, (uint32_t)mo->used.size(), (uint16_t)g_tel.xrow, K_EXPERTS, (uint8_t)s->wave,
                                         (int16_t)tag, 0 });
                    }

                    if (mo->C == 1 || mo->used.empty())
                        return;

                    mo->down.resize(mo->used.size());
                    for (int c = 0; c < Model::RC; c++) {
                        const int first = Model::chunk_of(D, mo->C, c * (D / Model::RC));
                        const int lastc = Model::chunk_of(D, mo->C, (c + 1) * (D / Model::RC) - 1);
                        mo->columns[c] = (int)mo->used.size() * (lastc - first + 1);
                    }

                    for (int dom = 0; dom < (int)xc->lane.size(); dom++) {
                        for (int ui = mo->u0[dom]; ui < mo->u0[dom + 1]; ui++) {
                            Job* down = mo->down[ui] = add_job(s, xc->lane[dom], K_EXPERTS, tag);
                            down->items = down->wait = mo->C;
                            down->cpu = [=](Job&, int i) {
                                m->expert_down(xc, l, *mo, ui * mo->C + i);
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
                            Job* g = mo->after[ui] = add_job(s, xc->lane[d], K_EXPERTS, tag);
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

        Job* done = add_job(s, m->cpu, K_COMBINE, tag);
        done->prep = [mo](Job& j) {
            j.items = 0;
            mo->buf.release();
        };

        edge(sum, done);
        return sum;
    }

    // One step of this wave, as qfn::Pipe::plan's (CPU expert policy); with mtp, DSpark's drafts for its sampled segments
    Step* plan(shared_ptr<vector<Seg>> segs, uint32_t id, bool mtp = false, shared_ptr<Chain> after = {}, shared_ptr<Chain> sig = {}) {
        heap::Scope scope(heap::Scheduler);
        auto* s = new Step;
        s->id = id;
        s->wave = wave;
        s->t0 = now_ns();

        vector<Seg>& sg = *segs;
        Meta& M = *stages[0]->hm;
        meta_init(M);
        int T = 0, nsample = 0;
        auto tok = make_shared<vector<int>>();
        auto img = make_shared<vector<const float*>>();
        M.nseg = (int)sg.size();
        M.nlog = 0;
        M.n2 = M.nc = 0;
        for (int i = 0; i < M.nseg; i++) {
            Seg& g = sg[i];
            const int n = (int)g.tok.size(), p0 = (int)(g.sq->toks.size() + g.sq->ahead.size());
            M.s0[i] = T;
            M.sn[i] = n;
            M.sslot[i] = g.sq->slot;
            M.sbuf[i] = 0;
            M.ckpt[i] = -1;
            g.p0 = p0;
            for (int k = 0; k < 3; k++) {
                const int p = p0 - 1 - k, nt = (int)g.sq->toks.size();
                g.prev[k] = p < 0 ? -1 : p < nt ? g.sq->toks[p] : g.sq->ahead[p - nt];
            }
            for (int k = 0; k < n; k++) {
                const float* im = g.sq->erow(p0 + k);
                M.pos[T + k] = p0 + k;
                M.slot[T + k] = g.sq->slot;
                M.tseg[T + k] = i;
                M.rp[T + k][0] = p0 + k;
                M.rp[T + k][1] = im != nullptr;   // the routing's vision bias, no Engram
                M.rp[T + k][2] = 0;
                img->push_back(im);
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
            if (g.prompt)
                s->prefill += n;
        }

        M.T = T;
        for (size_t k = 1; k < stages.size(); k++)
            memcpy(stages[k]->hm, &M, meta_bytes(M));
        s->tokens = T;
        s->result = nsample;
        const int nlog = M.nlog;

        // The decoder (the layers from dec, the last KV source, on: they read only dec's latents and their own windows,
        // 128 positions back) of a prompt chunk that ends far enough before its prompt's end and its next cache point
        // (a snapshot) only runs dec's latents: nothing kept depends on its other outputs at these positions. A query
        // needs layer l's input from 127 (40 - l) positions back, so the margin covers the 20 layers and a chunk.
        // FB_DSF_FULL_PREFILL=1 runs every layer (for comparisons: the logits are the same)
        const int dec = stages[0]->kvsrc[NL - 1];
        static const bool full = getenv("FB_DSF_FULL_PREFILL") != nullptr;
        bool skip = !full && dec > 0 && !sg.empty();
        for (Seg& g : sg) {
            const Seq& q = *g.sq;
            const int end = g.p0 + (int)g.tok.size();
            int horizon = (int)(q.toks.size() + q.ahead.size() + g.tok.size() + q.pending.size());
            for (int k : q.keep)
                if (k >= end)
                    horizon = std::min(horizon, k);
            skip &= g.prompt && !g.nlog && end + (NL - dec) * KP + 2 * KP <= horizon;
        }

        Job* gate = nullptr;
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

        if (sig)   // no Engram history: nothing waits on it (NL: DSpark's window latents, below)
            sig->signal(NL + 2);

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

        vector<vector<Job*>> pre(stages.size());
        vector<Job*> metaj(stages.size());
        for (size_t k = 0; k < stages.size(); k++) {
            Model* m = stages[k];
            pre[k].push_back(metaj[k] = copy(*m, C_META, -1, 1, m->md, m->hm, meta_bytes(*m->hm)));
        }

        // source layer l's latents of the step's rows (and, after its mixer, the candidate blocks) from stage m to the
        // later stages that keep a copy of its pages, before their first job
        auto copies = [&](Model* m, int l, Job* after, bool cand) {
            for (size_t k = 0; k < stages.size(); k++) {
                Model* c = stages[k];
                if (c->msrc != l)
                    continue;
                const size_t T2 = TMAX + 2;
                Job* ld = copy(*m, C_RESIDUAL, l, 2, c->hL, m->lat, (size_t)T * AD * 4);
                Job* kd = copy(*m, C_RESIDUAL, l, 2, c->hL + T2 * AD, m->ikb, (size_t)T * ID * 4);
                Job* lu = copy(*c, C_RESIDUAL, l, 1, c->lat, c->hL, (size_t)T * AD * 4);
                Job* ku = copy(*c, C_RESIDUAL, l, 1, c->ikb, c->hL + T2 * AD, (size_t)T * ID * 4);
                edge(after, ld);
                edge(after, kd);
                edge(ld, lu);
                edge(kd, ku);
                Job* put = gpu(*c, K_QSA, l, [c, l, T](cudaStream_t q) { c->run(l * 8 + 6, T, q, [=](cudaStream_t sq) { c->copy_put(T, sq); }); });
                edge(lu, put);
                edge(ku, put);
                edge(metaj[k], put);
                pre[k].push_back(put);
                if (cand && l == m->cand) {
                    const size_t cb = (size_t)T * (CTX / CBS);
                    Job* cd = copy(*m, C_RESIDUAL, l, 2, c->hC, m->cmask, cb);
                    edge(after, cd);
                    Job* cu = copy(*c, C_RESIDUAL, l, 1, c->cmask, c->hC, cb);
                    edge(cd, cu);
                    pre[k].push_back(cu);
                }
            }
        };

        auto enter = [&](Model* m, Job* j) {
            const size_t k = std::find(stages.begin(), stages.end(), m) - stages.begin();
            for (Job* p : pre[k])
                edge(p, j);
            pre[k].clear();
        };

        // the embedding on IO workers, up to stage 0 (the residual and the first collapse)
        Model* m0 = stages[0];
        const int nr = (T + Model::ER - 1) / Model::ER;
        Job* emb = cpun(K_EMBED, -1, nr,
                        [m0, tok, img, T](int i) { m0->embed(tok->data(), img->data(), i * Model::ER, std::min(T, (i + 1) * Model::ER)); });
        emb->lane = m0->xc->io;
        Job* prev = copy(*m0, C_EMBED, -1, 1, m0->R, m0->hR, (size_t)T * DR * 4);
        edge(emb, prev);
        Job* pup = copy(*m0, C_EMBED, -1, 1, m0->P, m0->hP, (size_t)T * NB * 4);
        edge(emb, pup);
        edge(pup, prev);

        // the Engram rows of each module on IO workers, up to its layer's stage
        Job* eng_up[NG] = {};
        for (int ei = 0; ei < NG; ei++) {
            const int le = m0->elayer[ei];
            Model* pm = &at(le);
            Job* rj = cpun(K_NGRAM, le, nr, [pm, segs, ei](int i) {
                const int r0 = i * Model::ER, r1 = r0 + Model::ER;
                int r = 0;
                for (auto& g : *segs) {
                    const int n = (int)g.tok.size();
                    if (r < r1 && r + n > r0)
                        pm->ngram_rows(g, r, std::max(r0 - r, 0), std::min(r1 - r, n), ei);
                    r += n;
                }
            });

            rj->lane = pm->xc->io;
            eng_up[ei] = copy(*pm, C_NGRAM, le, 1, pm->e[ei], pm->he[ei], (size_t)T * NGH * ED * 4);
            edge(rj, eng_up[ei]);
        }

        Job* last_routing = nullptr;
        for (int l = 0; l < NL; l++) {
            Model* m = &at(l);
            if (skip && l > dec) {   // nothing to run: a chained chunk after this one need not wait for it either
                if (sig)
                    sig->signal(l);
                continue;
            }

            // stage boundary: the residual (and P) through this stage's pinned staging; bf16 is packed into the sending
            // stage's o scratch and unpacked from the receiving stage's
            if (l == m->l0 && l > 0) {
                Model* src = &at(l - 1);
                const int rf = residual;
                const size_t rb = (size_t)T * DR * (rf ? 2 : 4);
                if (rf) {
                    Job* pack = gpu(*src, K_COPY, l, [src, T](cudaStream_t q) { op_to_half(src->R, (uint16_t*)src->o, (size_t)T * DR, true, q); });
                    pack->what = C_RESIDUAL;
                    edge(prev, pack);
                    prev = pack;
                }

                Job* down = copy(*src, C_RESIDUAL, l, 2, m->hR, rf ? (const void*)src->o : src->R, rb);
                edge(prev, down);
                Job* pdown = copy(*src, C_RESIDUAL, l, 2, m->hP, src->P, (size_t)T * NB * 4);
                edge(prev, pdown);
                Job* up = copy(*m, C_RESIDUAL, l, 1, rf ? (void*)m->o : m->R, m->hR, rb);
                edge(down, up);
                Job* pu = copy(*m, C_RESIDUAL, l, 1, m->P, m->hP, (size_t)T * NB * 4);
                edge(pdown, pu);
                edge(pu, up);
                prev = up;
                if (rf) {
                    Job* unpack = gpu(*m, K_COPY, l, [m, T](cudaStream_t q) { op_from_half((const uint16_t*)m->o, m->R, (size_t)T * DR, true, q); });
                    unpack->what = C_RESIDUAL;
                    enter(m, unpack);
                    edge(up, unpack);
                    prev = unpack;
                }
                if (src->l0 == 0) {
                    Job* p0 = cpu1(K_PLAN, l, [s] {
                        s->past0 = true;
                        g_inbox.wake();
                    });

                    edge(down, p0);
                }
            }

            if (m->eng[l] >= 0) {
                Job* ej = gpu(*m, K_ENGRAM, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 4, T, q, [=](cudaStream_t sq) { m->engram(l, T, sq); }); });
                enter(m, ej);
                edge(prev, ej);
                edge(eng_up[m->eng[l]], ej);
                prev = ej;
            }

            if (skip && l == dec) {
                Job* lj = gpu(*m, K_QSA, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 5, T, q, [=](cudaStream_t sq) { m->latents(l, T, sq); }); });
                enter(m, lj);
                edge(prev, lj);
                chained(lj, l);
                copies(m, l, lj, false);
                prev = lj;
                continue;
            }

            Job* mix = gpu(*m, K_QSA, l, [m, l, T](cudaStream_t q) { m->run(l * 8, T, q, [=](cudaStream_t sq) { m->mixer(l, T, sq); }); });
            enter(m, mix);
            edge(prev, mix);
            chained(mix, l);
            copies(m, l, mix, true);
            Job* rt = gpu(*m, K_ROUTE, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 1, T, q, [=](cudaStream_t sq) { m->route(l, T, sq); }); });
            edge(mix, rt);
            if (last_routing && last_routing->lane == rt->lane)
                edge(last_routing, rt);

            Job* cpu_sum = nullptr;
            if ((int)m->xc->L[l].ex.size() == NE) {
                m->xc->n_hit += T * TOPK;
                m->xc->n_all += T * TOPK;
            } else {
                Job* to_cpu = add_job(s, m->g, K_COPY, l, 2);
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
                auto mo = make_shared<Model::Moe>();
                int nw = 0;
                for (CpuLane* c : m->xc->lane)
                    nw += c->workers;
                cpu_sum = cpu_experts(s, m, m->xc, mo, l, T, to_cpu, [=] { m->routing(*mo, l, T, nw, m->xc->tail && !s->prefill); }, l);
            }

            Job* gx = nullptr;
            if (!m->xc->L[l].ex.empty()) {
                gx = gpu(*m, K_EXPERTS, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 2, T, q, [=](cudaStream_t sq) { m->moe(l, T, sq); }); });
                edge(rt, gx);
            }

            Job* cb = gpu(*m, K_COMBINE, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 3, T, q, [=](cudaStream_t sq) { m->combine(l, T, sq); }); });
            edge(gx ? gx : rt, cb);
            if (cpu_sum)
                edge(cpu_sum, cb);
            prev = cb;
        }

        // DSpark's window latents of the step's rows, after the previous prompt chunk's (a later chunk's blocks read both)
        Model* h = &last();
        if (h->sring && !skip) {
            Job* sj = gpu(*h, K_MTP, -1, [h, T](cudaStream_t q) { h->run(NL * 8 + 7, T, q, [=](cudaStream_t sq) { h->spark_seed(T, sq); }); });
            edge(prev, sj);
            chained(sj, NL);
            prev = sj;
        } else if (sig) {
            sig->signal(NL);
        }

        static const char* sdump = getenv("FB_DSPARK_DUMP");
        if (sdump && h->sh && !skip) {
            Job* dj = cpu1(K_HEAD, -1, [h, tok, T] { h->spark_dump(sdump, tok->data(), T); });
            edge(prev, dj);
            prev = dj;
        }

        // the head, its logits (or each row's candidates) to the CPU, then sampling
        bool cand = qfn::sample_cands && nsample > 0;
        for (Seg& g : sg)
            cand &= !g.sample || g.sq->plain(Model::CAND_K);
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
            if (!nsample)
                return s;

            prev = logits_d2h;
        }

        auto idx = make_shared<vector<int>>();
        for (int i = 0; i < (int)sg.size(); i++)
            if (sg[i].sample)
                idx->push_back(i);
        Job* smp = add_job(s, stages[0]->cpu, K_HEAD, -1);
        smp->items = nsample;
        smp->cpu = [h, segs, idx, cand](Job&, int i) {
            Seg& g = (*segs)[(*idx)[i]];
            thread_local vector<float> row(NV);
            auto at = [&](int k) { return (const float*)h->hlogits + (size_t)(g.lrow0 + k) * NV; };
            auto ban = [&](const float* lo, int k) {
                return g.sq->adjust(lo, row, g.tok, g.draft >= 0 ? k + 1 : (int)g.tok.size(), k, g.out);
            };
            auto draw = [&](int k) {
                return cand ? h->sample_cand(g.lrow0 + k, g.sq->smp, g.sq->rng) : Model::sample(ban(at(k), k), g.sq->smp, g.sq->rng);
            };

            if (g.draft >= 0) {   // DSpark's drafts after the first token, as qfn::Pipe::plan's: each kept while it comes out
                g.out = draw(0);
                g.outs.assign(1, g.out);
                for (int k = 1; k < (int)g.tok.size() && g.outs[k - 1] == g.tok[k]; k++)
                    g.outs.push_back(draw(k));
                g.acc = (int)g.outs.size();
            } else {
                g.out = draw(g.nlog - 1);
            }
        };

        edge(prev, smp);
        if (gate)
            edge(gate, smp);

        // DSpark: a block of drafts after each sampled segment's last kept token (up to LMAX / SBS segments whose blocks
        // stay inside the context), its blocks as layers with their CPU experts, the head and the Markov chain; a
        // segment's drafts are those whose confidences' product (the chance all before stood) is mtp_min_p or more
        auto ds = make_shared<vector<int>>();
        for (int i = 0; i < (int)sg.size() && h->sring && mtp; i++)
            if (sg[i].sample && sg[i].sq->mtp_ok && sg[i].p0 + (int)sg[i].tok.size() + SBS < CTX && (int)ds->size() < LMAX / SBS)
                ds->push_back(i);
        if (ds->empty())
            return s;

        const int n = (int)ds->size() * SBS;
        Job* sin = add_job(s, stages[0]->cpu, K_MTP, -1);
        sin->cpu = [h, segs, ds, s](Job&, int) {
            s->mtp_t0 = now_ns();
            h->spark_plan(*segs, *ds);
        };
        edge(smp, sin);
        Job* sup = add_job(s, h->g, K_COPY, -1, 1);
        sup->what = C_MTP;
        sup->aux = (uint32_t)(meta_bytes(M) + (size_t)n * (DR + NB) * 4);
        sup->gpu = [h, n](Job&, void* q) {
            const auto st = (cudaStream_t)q;
            CK(cudaMemcpyAsync(h->smd, h->hsm, meta_bytes(*h->hsm), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(h->R, h->hR, (size_t)n * DR * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(h->P, h->hP, (size_t)n * NB * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(h->sdid, h->hsdid, (size_t)n / SBS * (SBS + 1) * 4, cudaMemcpyHostToDevice, st));
        };

        edge(sin, sup);
        prev = sup;
        int nw = 0;
        for (CpuLane* c : h->dxc->lane)
            nw += c->workers;
        for (int b = 0; b < SNB; b++) {
            const int tag = NL + b;
            Job* mix = gpu(*h, K_MTP, tag, [h, b, n](cudaStream_t q) { h->run(4096 + b * 8, n, q, [=](cudaStream_t sq) { h->spark_mixer(b, n, sq); }); });
            edge(prev, mix);
            Job* rt = gpu(*h, K_ROUTE, tag, [h, b, n](cudaStream_t q) { h->run(4096 + b * 8 + 1, n, q, [=](cudaStream_t sq) { h->spark_route(b, n, sq); }); });
            edge(mix, rt);
            Job* cpu_sum = nullptr;
            if ((int)h->dxc->L[b].ex.size() != SNE) {
                Job* to_cpu = add_job(s, h->g, K_COPY, tag, 2);
                to_cpu->what = C_TO_CPU;
                to_cpu->gpu = [h, b, n](Job&, void* st) {
                    const size_t A = (size_t)n * SMK, o = b * Model::A2;
                    CK(cudaMemcpyAsync(h->hsids + o, h->ids, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                    CK(cudaMemcpyAsync(h->hswts + o, h->wts, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                    CK(cudaMemcpyAsync(h->hspos + o, h->pos, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                    CK(cudaMemcpyAsync(h->hxf, h->xf, (size_t)n * D * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                };

                to_cpu->aux = (uint32_t)((size_t)n * (3 * SMK * 4 + D * 4));
                edge(rt, to_cpu);
                auto mo = make_shared<Model::Moe>();
                const size_t o = b * Model::A2;
                cpu_sum = cpu_experts(s, h, h->dxc, mo, b, n, to_cpu,
                                      [=] { h->routing(h->dxc, *mo, b, SMK, h->hsids + o, h->hspos + o, h->hswts + o, n, nw); }, tag);
            }

            Job* gx = nullptr;
            if (!h->dxc->L[b].ex.empty()) {
                gx = gpu(*h, K_EXPERTS, tag, [h, b, n](cudaStream_t q) { h->run(4096 + b * 8 + 2, n, q, [=](cudaStream_t sq) { h->spark_moe(b, n, sq); }); });
                edge(rt, gx);
            }

            Job* cb = gpu(*h, K_COMBINE, tag, [h, b, n](cudaStream_t q) { h->run(4096 + b * 8 + 3, n, q, [=](cudaStream_t sq) { h->spark_combine(b, n, sq); }); });
            edge(gx ? gx : rt, cb);
            if (cpu_sum)
                edge(cpu_sum, cb);
            prev = cb;
        }

        Job* shd = gpu(*h, K_MTP, -1, [h, n](cudaStream_t q) { h->run(4096 + SNB * 8, n, q, [=](cudaStream_t sq) { h->spark_head(n, sq); }); });
        edge(prev, shd);
        Job* drafts = add_job(s, h->g, K_COPY, -1, 2);
        drafts->what = C_DRAFTS;
        drafts->gpu = [h, n](Job&, void* q) {
            CK(cudaMemcpyAsync(h->hsdid, h->sdid, (size_t)n / SBS * (SBS + 1) * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
            CK(cudaMemcpyAsync(h->hsconf, h->sconf, (size_t)n * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
        };

        edge(shd, drafts);
        Job* to_segs = add_job(s, stages[0]->cpu, K_MTP, -1);
        to_segs->cpu = [h, segs, ds, s](Job&, int) {
            s->mtp_ns = now_ns() - s->mtp_t0;
            for (int g = 0; g < (int)ds->size(); g++) {
                Seg& sq = (*segs)[(*ds)[g]];
                const int* id = h->hsdid + g * (SBS + 1);
                double stand = 1;
                sq.mdraft = -1;
                sq.mmore.clear();
                sq.mstand.clear();
                for (int i = 0; i < SBS && (stand *= h->hsconf[g * SBS + i]) >= qfn::mtp_min_p; i++) {
                    if (i)
                        sq.mmore.push_back(id[i + 1]);
                    else
                        sq.mdraft = id[1];
                    sq.mstand.push_back((float)stand);
                }
            }
        };

        edge(drafts, to_segs);
        return s;
    }
};

}   // namespace dsf
