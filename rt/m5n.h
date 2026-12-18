#pragma once
// Mistral 5 Nano (M5N, tool/m5n_pack.py's mistral5n) on the runtime, with GLM's shape of it (rt/glm.h): pipeline
// stages by block range, the hottest experts resident and the misses on the CPU, one step per wave of segments, QFN's
// recurrent-state buffers. The forward pass (RUNTIME.md 2.9, Mistral's MistralLarge5ForCausalLM):
//   S_s = E[tok] (3 streams); per block: x = read(S; attn), the shortcut xs = read(S; short) of the same S (MoE blocks),
//   the mixer's y, S = write(S, y; attn); then the FFN (if any): xf = read(S; ffn), u = dense(xf), or the latent MoE of
//   xs plus the shared expert of xf, S = write(S, u; ffn). read(S) = RMSNorm(sum_s sigmoid(r_s) S_s; w);
//   write(S, u) = S_s (1 - 0.1 sigmoid(-k_s)) + 2 sigmoid(w_s) u. logits = W_out read(S; output)
//   GDP (32 blocks): q, k, v = SiLU(causal conv4(W x)), 24 heads of 128 (k, v: 3 Householder steps a token, v of 64), q and
//   each k L2-normed; per token the gated delta rule 3 times (the decay exp(-exp(A_log) softplus(a + dt_bias)) before the
//   first), out = W_o (RMSNorm_64(o silu(W_g x)) w)
//   MQA (8 blocks): 16 heads of 256 over one K and V head, no positions, scores / 16; a query sees every position up to
//   2048, then the 2048 its indexer scores best (4 heads of 128, sum_h w_h relu(q_h . k_j), LayerNorm-ed keys)
//   MoE: 10 of 512 experts by sigmoid scores with a bias (the weights the scores over their sum times 3.16), in a 768-wide
//   latent: r = W_up RMSNorm(sum_e w_e W2_e relu2(W1_e W_down xs)); plus a shared expert; relu2(h) = max(0, 16 tanh(h/16))^2
// The state of a slot: the GDP states and convolution tails in QFN's buffers (a step with drafts writes the state after
// each of them); a KV page holds each attention block's K, V and index keys of its 128 positions (and the MTP layer's).
// MTP (the package's mtp manifest, on the last GPU): a single-stream block over x = W_eh [RMSNorm(E[next]; enorm) |
// RMSNorm(h; hnorm)], h the head's read (its norm included) of the row: sparse MQA with its own KV cache and indexer, then
// the latent MoE of RMSNorm(x; short) (512 experts, every one resident) plus the shared expert of RMSNorm(x + a; ffn);
// out = RMSNorm(x + a + moe; norm), the draft the lm head's argmax of it. A chain's further level runs the block on out
// and its draft's embedding, a position on.
#include "qfn.h"
#include "m5n_ops.h"
#include "../model/mistral-5-nano.h"

namespace m5n {
using fbr::Tensor;
using qfn::Chain;
using qfn::deq;
using qfn::Sampling;
using qfn::Seg;
using qfn::Seq;
using qfn::Wt;

using XCache = ExpertCacheT<NL, NE, FF, DL>;   // (blocks without a MoE: none); bundles [up | down], in the latent

inline int &TMAX = step_tokens, &LMAX = step_rows;   // tokens, logit rows a step
constexpr int QC = 16;                // indexer queries a pass (its score rows)
inline int& CTX = context_tokens;
constexpr int GC = GQ + GKW + GVW;    // GDP convolution channels: q | k | v
constexpr size_t GS = (size_t)GH * GK * GV;   // a GDP layer's state

// One wave's view of one pipeline stage, as glm::Model's: blocks l0 .. l1 - 1 on one GPU
struct Model {
    struct Layer {
        Wt attn_norm, ffn_norm, short_norm;
        Wt ar, aw, ak, fr, fw, fk, sr;          // the wide residual's logits: the mixer's read, write, retention; the FFN's; the shortcut's read
        Wt wq, wk, wv, cq, ck, cv, wa, wb, alog, dtb, wg, onorm;   // GDP: q, k, v, their convolutions, the decay's and beta's
                                                                    // projections, A_log, dt_bias, the output gate and norm
        Wt q, k, v;                             // MQA
        Wt iqn_w, iqn_b, iq, ik, ikn_w, ikn_b;  // the indexer: q's LayerNorm and projection, keys and their LayerNorm
        float* iw = nullptr;                    // its head weights, scaled by 1 / sqrt(512) (f32 [4][D] on this GPU)
        Wt wo;                                  // the mixer's output
        Edit mix_edit, ffn_edit;                // the abliteration's edits of it and of the FFN's output (the shared expert's and
                                                // the latent's projection up, or a dense block's down)
        Wt up, down;                            // a dense block's FFN
        Wt router, bias, ldown, lnorm, lup;     // routing, its selection bias, the latent's projections and norm
        Wt sh_up, sh_down;                      // shared expert
    };

    TensorCache& tc;
    GpuLane* g;
    CpuLane* cpu;
    XCache* xc;
    int l0 = 0, l1 = NL;
    int nslot = 1;
    int npage = 32;

    // hyperparameters
    float eps = 1e-5f, leps = 1e-6f;   // RMSNorm, the indexer's LayerNorms
    float clamp = 16, rscale = 3.16f;  // relu2's tanh scale, routing weight scale

    Layer L[NL];
    Wt out_norm, out, out_read;
    float mixc[NR] = {};   // the head's read's gates, sigmoid(output_read): Residual view's rows (mix)

    // ---- device workspace (this wave's), rows of up to TMAX + 2 tokens
    float* R;                 // the residual: 3 streams of D a token
    float *x, *y, *xs;        // a sublayer's input and output, the shortcut read
    float *gq, *gk, *gv, *ga, *gb, *gz, *go;   // GDP: q, k, v, the decay's and beta's logits, the gate, the output
    float *q, *kk, *vv;       // MQA
    float *xn, *iq, *iwt, *ikb, *isc;   // the indexer: the LayerNorm-ed input, q, head weights, keys, score rows (QC of the context)
    int* sel;                 // each query's positions (ITOP)
    float *o, *part;          // the heads' outputs, the attention's split sums
    float* half;              // scratch for a bf16 residual crossing a stage boundary (T DR halves)
    float* lg;                // router logits
    int* ids;
    float* wts;
    int *pos, *ng, *gslot, *goff, *rows, *tiles, *nmiss;
    static constexpr int SB = 8;                       // experts per prefill streaming batch (double-buffered)
    static constexpr size_t MAX_XBYTES = 4u << 20;     // upper bound per expert bundle for pinned staging sizing
    uint8_t* xslab[2] = {};                            // non-evicting GPU scratch slabs for streamed prefill experts
    int *xmap[2] = {}, *pos_s = nullptr, *nmiss_s = nullptr;
    size_t xstride = 0;                                // bytes per slot in xslab
    uint8_t* hxslab[2] = {};                           // pinned host staging for streamed prefill experts
    int* hxmap[2] = {};
    float *xf, *hg, *ys;      // the FFN input, the shared expert's (a dense block's) hidden rows and output
    float *zl, *yg, *rn, *yl; // the latent: the experts' input, the resident experts' sum, its norm, its projection up
    float *gu, *hh, *yd;      // the resident experts' up rows, hidden rows, output rows
    float *Rg, *xh;           // the head's rows
    float* logits = nullptr;
    Meta* md;
    CuAct act{};

    // sampling candidates (last stage), as QFN's
    static constexpr int CAND_K = 256, CCAP = 2048;
    uint32_t *chist = nullptr, *csel = nullptr;
    float *cval = nullptr, *hcval = nullptr;
    int *cidx = nullptr, *ccnt = nullptr, *hcidx = nullptr, *hccnt = nullptr;

    // ---- the sequence state of nslot slots (wave 0's; strides in elements), as glm::Model's
    void* S = nullptr;       // GDP states [buffer][layer][head][k 128][v 64], format sfmt
    float* ctail = nullptr;  // convolution tails [buffer][layer][3][q | k | v]
    void* kvp = nullptr;     // [layer][page][M5N_PAGE], format kvt
    int kvt = KV_F16;
    int sfmt = 2;
    int n2 = 0;                                                  // slots with more than one state buffer
    int nbuf = std::max(qfn::mtp_depth, qfn::copy_depth) + 1;    // a chain slot's buffers
    int nc() const { return std::min(n2, qfn::mtp_chain); }
    size_t sS = 0, sC = 0;   // per state buffer: GDP states, convolution tails
    vector<int> dvoc;
    int sbytes() const { return sfmt ? 2 : 4; }

    // ---- the MTP layer (last stage): weights, its KV cache (in the same page numbers), workspace, staging
    struct Mtp {
        Layer b;                     // its block: attention, indexer, router, latent, shared expert, norms
        Wt enorm, hnorm, eh, norm;   // the input's norms and projection, the output's norm
        Wt up, down;                 // the routed experts, all of them ([expert][rows][K]) when on GPU
        bool exp_cpu = false;        // offload MTP's 512 experts (1.71 GB) to CPU/DRAM for +512 main GPU experts
        int exp_tg = 0, exp_td = 0;
        size_t exp_ldg = 0, exp_ldd = 0;
        vector<uint8_t> up_dram, dn_dram;
        const uint8_t *up_ptr = nullptr, *dn_ptr = nullptr;
    };
    bool has_mtp = false;
    Mtp mtp;
    int depth = qfn::mtp_depth;          // its chain's levels at most
    void* Km = nullptr;                  // its KV pages (M5N_PAGE each), npage and the chain's trash page
    int trash = -1;
    const uint8_t* embq = nullptr;       // the chain's drafts' embeddings: token_embd's Q8_0 rows in mapped host memory
    float *me = nullptr, *mx = nullptr;  // its rows' next tokens' embeddings, their block input
    float *mh = nullptr, *mo = nullptr;  // the draft rows' block input, output (normed: the next level's hidden)
    int* mrow = nullptr;                 // per MTP row: its row of R
    int* dids = nullptr;                 // the drafts, [level][LMAX]
    float *dprob = nullptr, *amx = nullptr;   // their draft-head probabilities, the argmax's scratch
    int* dslot_all = nullptr;            // expert -> slot, the identity (or all -1 when mtp.exp_cpu)
    Meta *mm = nullptr, *mq = nullptr;   // the MTP rows' metadata, the draft rows' of each level
    Meta *hmm = nullptr, *hmq = nullptr; // their host staging, and mrow's, the embeddings', the drafts'
    int *hmrow = nullptr, *hdids = nullptr;
    float *hme = nullptr, *hdprob = nullptr;
    int* hmtp_ids = nullptr;             // pinned/mapped staging for CPU MTP experts
    float *hmtp_wts = nullptr, *hmtp_zl = nullptr, *hmtp_yr = nullptr;
    vector<float> mtp_out_tmp;           // scratch [LMAX * TOPK * DL] for parallel CPU MTP experts
    vector<uint8_t> mtp_axe;             // quantized zl rows for CPU MTP experts
    int mtp_rows = 0, mtp_drafts = 0;    // MTP rows and draft rows of the current step (set by its CPU job)
    int mtp_levels = 1;                  // and its chain's levels (1: no chain, no segment's would be verified)
    int mtp_key() const { return 65536 + (mtp_levels > 1) * 1024 + mtp_drafts; }   // its graph (GPU experts)
    int mtp_key_pre(int lv) const { return lv == 0 ? 65536 + mtp_drafts : 65536 + 1024 + lv * 256 + mtp_drafts; }
    int mtp_key_mid(int lv) const { return 65536 + 2048 + lv * 256 + mtp_drafts; }
    int mtp_key_post(int lv) const { return 65536 + 4096 + lv * 256 + mtp_drafts; }
    bool mtp_on() const { return has_mtp && l1 == NL; }

    // ---- pinned host staging
    static constexpr int HOST_T = 16;   // steps up to this long stage CPU leg inputs inside route()
    float* hR;    // the residual: the embedding, or the previous stage's
    float* hxf;   // the CPU experts' input rows (the latent)
    float* hxf_s = nullptr;   // per-layer mapped staging for T <= HOST_T
    float* hyr;   // their sum (mapped: the combine reads it)
    bool stage = true;
    float* hlogits = nullptr;
    float* hmind = nullptr;   // the followed sequence's last rows of the residual for g_mind (last stage, Residual view)
    float* hwts;
    int *hids, *hpos;
    Meta* hm;

    int graph_max = 16;
    GraphCache graphs;
    uint8_t* scratch_ptr = nullptr;   // pure per-step GPU scratch [R, md) reusable when no wave step is in flight
    size_t scratch_len = 0;

    // ---- Zero-extra-VRAM super-batch prefill (T_S up to 8192 in SUP_TILE=512 tiles, 3-deep 10-expert H2D ring, reusing scratch_ptr)
    static constexpr int SUP_TILE = 512;
    static constexpr int SUP_STREAM_ROWS = 8192;
    static constexpr int SUP_SB = 10;
    static constexpr int SUP_RING = 3;
    static constexpr int QC_SUP = 16;
    bool super_active = false;
    bool act_need_min = false;
    int super_host_cap = 0;
    int *hids_sup = nullptr, *hpos_sup = nullptr;
    float *hwts_sup = nullptr, *hxf_sup = nullptr, *hyr_sup = nullptr;
    uint8_t* hmeta_sup = nullptr;
    size_t hmeta_sup_bytes = 0;
    static constexpr int SUP_MAX_BATCHES = 64;
    int* hxmap_sup[SUP_RING] = {};
    int* hxmap_sup_all = nullptr;   // [SUP_MAX_BATCHES * NE] pre-filled in count->cpu when zc==true (zero io-thread round-trips!)
    uint8_t* hxslab_sup[SUP_RING] = {};
    struct SuperBufs {
        float *R_s = nullptr, *zl_s = nullptr, *yg_s = nullptr, *wts_s = nullptr;
        int *ids_s = nullptr, *pos_s_all = nullptr;
        uint8_t* xslab_r[SUP_RING] = {};
        int* xmap_r[SUP_RING] = {};
        uint8_t* md_sup = nullptr;
        size_t md_stride = 0;
        CuAct act_zl{};
        // saved normal pointers to restore on exit_super()
        float *R, *x, *y, *xs, *xf, *yl, *gu, *hh, *hg, *rn, *gq, *gk, *gv, *ga, *gb, *gz, *go;
        float *q, *kk, *vv, *xn, *iq, *iwt, *ikb, *o, *isc, *part, *lg, *ys, *zl, *yg, *wts, *yd;
        float *logits, *Rg, *xh, *cval, *me, *mx;
        int *sel, *ids, *pos, *rows, *ng, *tiles, *gslot, *goff, *nmiss, *pos_s, *nmiss_s, *cidx, *ccnt;
        uint32_t* csel;
        uint8_t* xslab[2];
        int* xmap[2];
        Meta* md;
        CuAct act;
        float *hxf, *hyr, *hwts;
        int *hids, *hpos;
    } sup{};

    static size_t al256(size_t n) { return (n + 255) & ~size_t(255); }
    size_t super_meta_stride() const { return al256(offsetof(Meta, page) + (size_t)std::max(npage, 1) * 4); }

    size_t super_need(int T_S) const {
        const size_t T = (size_t)T_S, TT = SUP_TILE, SR = SUP_STREAM_ROWS;
        const size_t NT = (T + TT - 1) / TT;
        size_t need = 0;
        need += al256(T * DR * 4);                      // R_s
        need += al256(T * DL * 4) * 2;                  // zl_s, yg_s
        need += al256(T * TOPK * 4) * 5;                // ids_s, wts_s, pos_s_all, pos_s, rows
        need += al256(T * DL) + al256(T * (DL / 32) * 4) + (act_need_min ? al256(T * (DL / 16) * 4) : 0);   // act_zl
        need += al256(SUP_SB * xstride) * SUP_RING;     // xslab_r[0..SUP_RING-1]
        need += al256(NE * 4) * (SUP_RING + 3) + al256((2 + NE + SR / 8 + 16) * 4);
        need += al256(NT * super_meta_stride());        // md_sup[0..NT-1] (eliminates per-tile H2D Meta copies!)
        need += al256((size_t)QC_SUP * CTX * 4) + al256(M5N_PART * 4);   // isc (QC_SUP=16 -> 32 MiB), part
        need += al256(TT * D * 4) * 3 + al256(TT * NE * 4);              // x, y, ys, lg
        const size_t gdp_f = TT * (GQ + GKW + GVW + GH + GH * GN + GO + GO) + 7 * 64;
        const size_t att_f = TT * (AH * AD + AD + AD + D + IH * ID + IH + ID + ITOP + AH * AD) + 9 * 64;
        const size_t mtp_f = att_f + 2 * (TT * D + 64);
        const size_t head_f = (size_t)3 * NV + DR + D + 3 * 64;
        const size_t gu_f = std::max({ SR * FF, gdp_f, mtp_f, head_f, TT * std::max(DFF, FF) });
        need += al256(gu_f * 4);                        // gu
        need += al256(SR * DL * 4);                     // yd
        need += al256(SR * FF) + al256(SR * (FF / 32) * 4) + (act_need_min ? al256(SR * (FF / 16) * 4) : 0);   // act
        need += al256(CCAP * 4) * 2 + 4096;             // csel, cval, cidx, ccnt
        return need;
    }

    int super_max_tokens() const {
        if (l0 > 0 || l1 < NL || !scratch_ptr || !xslab[0] || !xstride)
            return 0;
        static const int env_cap = [] {
            const char* s = getenv("FB_M5N_SUPER");
            return s ? atoi(s) : 8192;
        }();
        if (env_cap <= TMAX)
            return 0;
        for (int cand : { 10240, 8192, 6144, 4096 })
            if (cand <= env_cap && super_need(cand) <= scratch_len)
                return cand;
        return 0;
    }

    void ensure_super_host(int T_S, bool need_slab = false) {
        if (!hxmap_sup[0]) {
            for (int r = 0; r < SUP_RING; r++)
                CK(cudaHostAlloc((void**)&hxmap_sup[r], NE * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc((void**)&hxmap_sup_all, (size_t)SUP_MAX_BATCHES * NE * 4, cudaHostAllocPortable));
        }
        if (need_slab && !hxslab_sup[0]) {
            for (int r = 0; r < SUP_RING; r++)
                CK(cudaHostAlloc((void**)&hxslab_sup[r], SUP_SB * xstride, cudaHostAllocPortable));
        }
        if (super_host_cap >= T_S)
            return;
        auto free_h = [](void*& p) {
            if (p) {
                cudaFreeHost(p);
                p = nullptr;
            }
        };
        free_h((void*&)hids_sup);
        free_h((void*&)hpos_sup);
        free_h((void*&)hwts_sup);
        free_h((void*&)hxf_sup);
        free_h((void*&)hyr_sup);
        const int cap = std::max(T_S, super_max_tokens());
        auto alloc_h = [](void** p, size_t n) { CK(cudaHostAlloc(p, n, cudaHostAllocPortable | cudaHostAllocMapped)); };
        alloc_h((void**)&hids_sup, (size_t)cap * TOPK * 4);
        alloc_h((void**)&hpos_sup, (size_t)cap * TOPK * 4);
        alloc_h((void**)&hwts_sup, (size_t)cap * TOPK * 4);
        alloc_h((void**)&hxf_sup, (size_t)cap * DL * 4);
        alloc_h((void**)&hyr_sup, (size_t)cap * DL * 4);
        const size_t mbytes = ((size_t)cap + SUP_TILE - 1) / SUP_TILE * super_meta_stride();
        if (mbytes > hmeta_sup_bytes) {
            free_h((void*&)hmeta_sup);
            CK(cudaHostAlloc((void**)&hmeta_sup, mbytes, cudaHostAllocPortable));
            hmeta_sup_bytes = mbytes;
        }
        super_host_cap = cap;
    }

    void enter_super(int T_S) {
        ensure_super_host(T_S);
        // Save normal pointers
        sup.R = R; sup.x = x; sup.y = y; sup.xs = xs; sup.xf = xf; sup.yl = yl;
        sup.gu = gu; sup.hh = hh; sup.hg = hg; sup.rn = rn;
        sup.gq = gq; sup.gk = gk; sup.gv = gv; sup.ga = ga; sup.gb = gb; sup.gz = gz; sup.go = go;
        sup.q = q; sup.kk = kk; sup.vv = vv; sup.xn = xn; sup.iq = iq; sup.iwt = iwt; sup.ikb = ikb; sup.o = o; sup.sel = sel;
        sup.isc = isc; sup.part = part; sup.lg = lg; sup.ys = ys; sup.zl = zl; sup.yg = yg; sup.wts = wts; sup.yd = yd;
        sup.logits = logits; sup.Rg = Rg; sup.xh = xh; sup.cval = cval; sup.me = me; sup.mx = mx;
        sup.ids = ids; sup.pos = pos; sup.rows = rows; sup.ng = ng; sup.tiles = tiles; sup.gslot = gslot; sup.goff = goff;
        sup.nmiss = nmiss; sup.pos_s = pos_s; sup.nmiss_s = nmiss_s; sup.cidx = cidx; sup.ccnt = ccnt; sup.csel = csel;
        sup.xslab[0] = xslab[0]; sup.xslab[1] = xslab[1]; sup.xmap[0] = xmap[0]; sup.xmap[1] = xmap[1];
        sup.md = md;
        sup.act = act;
        sup.hxf = hxf; sup.hyr = hyr; sup.hwts = hwts; sup.hids = hids; sup.hpos = hpos;

        uint8_t* ptr = scratch_ptr;
        auto take = [&](size_t bytes) -> uint8_t* {
            uint8_t* r = ptr;
            ptr += al256(bytes);
            return r;
        };
        const size_t T = (size_t)T_S, TT = SUP_TILE, SR = SUP_STREAM_ROWS;
        sup.R_s = (float*)take(T * DR * 4);
        sup.zl_s = (float*)take(T * DL * 4);
        sup.yg_s = (float*)take(T * DL * 4);
        sup.ids_s = (int*)take(T * TOPK * 4);
        sup.wts_s = (float*)take(T * TOPK * 4);
        sup.pos_s_all = (int*)take(T * TOPK * 4);
        pos_s = (int*)take(T * TOPK * 4);
        rows = (int*)take(T * TOPK * 4);
        sup.act_zl.q = (int8_t*)take(T * DL);
        sup.act_zl.s = (float*)take(T * (DL / 32) * 4);
        sup.act_zl.m = act_need_min ? (float*)take(T * (DL / 16) * 4) : nullptr;
        for (int r = 0; r < SUP_RING; r++)
            sup.xslab_r[r] = take(SUP_SB * xstride);
        for (int r = 0; r < SUP_RING; r++)
            sup.xmap_r[r] = (int*)take(NE * 4);
        xslab[0] = sup.xslab_r[0]; xslab[1] = sup.xslab_r[1];
        xmap[0] = sup.xmap_r[0]; xmap[1] = sup.xmap_r[1];
        gslot = (int*)take(NE * 4);
        goff = (int*)take((NE + 1) * 4);
        tiles = (int*)take((2 + NE + SR / 8 + 16) * 4);
        ng = (int*)take(256);
        nmiss = ng + 16;
        nmiss_s = ng + 32;
        sup.md_stride = super_meta_stride();
        const size_t NT = (T + TT - 1) / TT;
        sup.md_sup = take(NT * sup.md_stride);
        isc = (float*)take((size_t)QC_SUP * CTX * 4);
        part = (float*)take(M5N_PART * 4);
        x = (float*)take(TT * D * 4);
        y = (float*)take(TT * D * 4);
        ys = (float*)take(TT * D * 4);
        xs = xf = yl = x;
        lg = (float*)take(TT * NE * 4);
        const size_t gdp_f = TT * (GQ + GKW + GVW + GH + GH * GN + GO + GO) + 7 * 64;
        const size_t att_f = TT * (AH * AD + AD + AD + D + IH * ID + IH + ID + ITOP + AH * AD) + 9 * 64;
        const size_t mtp_f = att_f + 2 * (TT * D + 64);
        const size_t head_f = (size_t)3 * NV + DR + D + 3 * 64;
        const size_t gu_f = std::max({ SR * FF, gdp_f, mtp_f, head_f, TT * std::max(DFF, FF) });
        gu = (float*)take(gu_f * 4);
        hh = hg = rn = gu;
        auto alias = [&](float*& p, size_t& off, size_t n) {
            off = (off + 63) & ~size_t(63);
            p = gu + off;
            off += n;
        };
        {
            size_t off = 0;
            alias(gq, off, TT * GQ); alias(gk, off, TT * GKW); alias(gv, off, TT * GVW);
            alias(ga, off, TT * GH); alias(gb, off, TT * GH * GN); alias(gz, off, TT * GO); alias(go, off, TT * GO);
        }
        {
            size_t off = 0;
            alias(q, off, TT * AH * AD); alias(kk, off, TT * AD); alias(vv, off, TT * AD); alias(xn, off, TT * D);
            alias(iq, off, TT * IH * ID); alias(iwt, off, TT * IH); alias(ikb, off, TT * ID);
            float* sf = nullptr; alias(sf, off, TT * ITOP); sel = (int*)sf;
            alias(o, off, TT * AH * AD);
            alias(me, off, TT * D);
            alias(mx, off, TT * D);
        }
        {
            size_t hoff = 0;
            alias(logits, hoff, (size_t)3 * NV);
            alias(Rg, hoff, DR);
            alias(xh, hoff, D);
        }
        yd = (float*)take(SR * DL * 4);
        act.q = (int8_t*)take(SR * FF);
        act.s = (float*)take(SR * (FF / 32) * 4);
        act.m = act_need_min ? (float*)take(SR * (FF / 16) * 4) : nullptr;
        csel = (uint32_t*)take(256);
        ccnt = (int*)take(256);
        cval = (float*)take(CCAP * 4);
        cidx = (int*)take(CCAP * 4);

        R = sup.R_s; zl = sup.zl_s; yg = sup.yg_s; ids = sup.ids_s; wts = sup.wts_s; pos = sup.pos_s_all;
        hxf = hxf_sup; hyr = hyr_sup; hwts = hwts_sup; hids = hids_sup; hpos = hpos_sup;
        super_active = true;
    }

    void bind_super_tile(int t0, int ti = -1) {
        R = sup.R_s + (size_t)t0 * DR;
        zl = sup.zl_s + (size_t)t0 * DL;
        yg = sup.yg_s + (size_t)t0 * DL;
        ids = sup.ids_s + (size_t)t0 * TOPK;
        wts = sup.wts_s + (size_t)t0 * TOPK;
        pos = sup.pos_s_all + (size_t)t0 * TOPK;
        if (ti >= 0)
            md = (Meta*)(sup.md_sup + (size_t)ti * sup.md_stride);
    }

    void exit_super() {
        if (!super_active)
            return;
        R = sup.R; x = sup.x; y = sup.y; xs = sup.xs; xf = sup.xf; yl = sup.yl;
        gu = sup.gu; hh = sup.hh; hg = sup.hg; rn = sup.rn;
        gq = sup.gq; gk = sup.gk; gv = sup.gv; ga = sup.ga; gb = sup.gb; gz = sup.gz; go = sup.go;
        q = sup.q; kk = sup.kk; vv = sup.vv; xn = sup.xn; iq = sup.iq; iwt = sup.iwt; ikb = sup.ikb; o = sup.o; sel = sup.sel;
        isc = sup.isc; part = sup.part; lg = sup.lg; ys = sup.ys; zl = sup.zl; yg = sup.yg; wts = sup.wts; yd = sup.yd;
        logits = sup.logits; Rg = sup.Rg; xh = sup.xh; cval = sup.cval; me = sup.me; mx = sup.mx;
        ids = sup.ids; pos = sup.pos; rows = sup.rows; ng = sup.ng; tiles = sup.tiles; gslot = sup.gslot; goff = sup.goff;
        nmiss = sup.nmiss; pos_s = sup.pos_s; nmiss_s = sup.nmiss_s; cidx = sup.cidx; ccnt = sup.ccnt; csel = sup.csel;
        xslab[0] = sup.xslab[0]; xslab[1] = sup.xslab[1]; xmap[0] = sup.xmap[0]; xmap[1] = sup.xmap[1];
        md = sup.md;
        act = sup.act;
        hxf = sup.hxf; hyr = sup.hyr; hwts = sup.hwts; hids = sup.hids; hpos = sup.hpos;
        super_active = false;
    }

    static constexpr int ER = 16;                      // embedding rows per work item
    static constexpr int MMA_T = 64;                   // tokens a step from which the experts run on the tensor cores
    static size_t a2() { return (size_t)(TMAX + 2) * TOPK; }   // routing entries per layer
    static constexpr int RC = 8;                       // the CPU sum in RC column chunks

    Model(TensorCache& t, GpuLane* gl, CpuLane* c, XCache* x_, int a_, int b_, int ns) : tc(t), g(gl), cpu(c), xc(x_), l0(a_), l1(b_), nslot(ns) {}

    // ---- setup

    Wt w(const string& name) {
        const Tensor& t = tc.model.get(name);
        const TEntry* e = tc.find(name);
        return { e ? e->ptr : t.data, t.type, t.nb1(), (int)t.ne[0], (int)t.ne[1] };
    }

    static auto space_dv(Space* sp) { return qfn::Model::space_dv(sp); }

    // the state's strides
    void sizes() {
        const size_t ng = gdp_before(l1) - gdp_before(l0);
        sS = ng * GS;
        sC = ng * 3 * GC;
    }

    int natt() const { return attn_before(l1) - attn_before(l0); }
    int ngdp() const { return gdp_before(l1) - gdp_before(l0); }

    template <class F> void state_buffers(F dv) {
        sizes();
        const size_t nb = sbuf_first(nslot, n2, nc(), nbuf);   // state buffers
        S = dv(sS * nb * sbytes() / 4 + 1, "GDP recurrent state");
        ctail = dv(sC * nb + 1, "Convolution tails");
        kvp = dv(((size_t)natt() * npage * M5N_PAGE * kv_bytes(kvt) + 3) / 4 + 1, "KV cache: K, V and index keys");
        if (mtp_on()) {
            Km = dv(((size_t)(npage + 1) * M5N_PAGE * kv_bytes(kvt) + 3) / 4 + 1, "MTP KV cache");
            trash = npage;
        }
    }

    void share_state(const Model& w0) {
        nslot = w0.nslot;
        npage = w0.npage;
        kvt = w0.kvt;
        sfmt = w0.sfmt;
        n2 = w0.n2;
        nbuf = w0.nbuf;
        sizes();
        S = w0.S;
        ctail = w0.ctail;
        kvp = w0.kvp;
        Km = w0.Km;
        trash = w0.trash;
        embq = w0.embq;
        mtp.up_ptr = w0.mtp.up_ptr;
        mtp.dn_ptr = w0.mtp.dn_ptr;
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
        x = dv(T2 * D, "workspace: x");
        y = dv(T2 * D, "workspace: y");
        xs = x;   // disjoint: route(xs) -> mixer(x) -> shared_moe(xf) -> combine(yl)
        xf = x;
        yl = x;
        if (l0 > 0 || l1 < NL)
            half = dv(T2 * DR / 2, "workspace: residual halves");
        const size_t A2 = a2();
        const size_t gdp_n = ngdp() ? T2 * (GQ + GKW + GVW + GH + GH * GN + GO + GO) + 7 * 64 : 0;
        const size_t att_n = (natt() || mtp_on()) ? T2 * (AH * AD + AD + AD + D + IH * ID + IH + ID + ITOP + AH * AD) + 9 * 64 : 0;
        const size_t mtp_io_n = mtp_on() ? att_n + 2 * (T2 * D + 64) : 0;
        const size_t head_n = l1 == NL ? (LMAX + 2) * (size_t)NV + LMAX * (size_t)(DR + D) + 3 * 64 : 0;
        const size_t hg_n = T2 * std::max(DFF, FF);
        gu = dv(std::max({ A2 * FF, gdp_n, att_n, mtp_io_n, head_n, hg_n }), "Expert up rows");
        hh = gu;   // m5n_relu2 is element-wise in place
        hg = gu;   // dense FFN / shared_moe / mtp_input: disjoint in time from moe(gu) and mixer(gu)
        rn = gu;   // combine latent norm: disjoint from moe(gu)
        auto alias = [&](float*& p, size_t& off, size_t n) {
            off = (off + 63) & ~size_t(63);
            p = gu ? gu + off : nullptr;
            off += n;
        };
        if (ngdp()) {   // mixer-only buffers: disjoint in time from post-mixer shared_moe / moe (gu)
            size_t off = 0;
            alias(gq, off, T2 * GQ);
            alias(gk, off, T2 * GKW);
            alias(gv, off, T2 * GVW);
            alias(ga, off, T2 * GH);
            alias(gb, off, T2 * GH * GN);
            alias(gz, off, T2 * GO);
            alias(go, off, T2 * GO);
        }
        size_t att_end = 0;
        if (natt() || mtp_on()) {
            size_t off = 0;
            alias(q, off, T2 * AH * AD);
            alias(kk, off, T2 * AD);
            alias(vv, off, T2 * AD);
            alias(xn, off, T2 * D);
            alias(iq, off, T2 * IH * ID);
            alias(iwt, off, T2 * IH);
            alias(ikb, off, T2 * ID);
            float* sf = nullptr;
            alias(sf, off, T2 * ITOP);
            sel = (int*)sf;
            alias(o, off, T2 * AH * AD);
            att_end = off;
            isc = dv((size_t)QC * CTX, "Indexer scores");
            part = dv(M5N_PART, "Attention split sums");
        }
        lg = dv(T2 * NE, "workspace: lg");
        ys = dv(T2 * D, "workspace: ys");
        zl = dv(T2 * DL, "workspace: latent");
        yg = dv(T2 * DL, "workspace: yg");
        if (l1 == NL) {
            size_t hoff = 0;
            alias(logits, hoff, (LMAX + 2) * (size_t)NV);
            alias(Rg, hoff, LMAX * (size_t)DR);
            alias(xh, hoff, LMAX * (size_t)D);
            csel = (uint32_t*)dv(LMAX * 3, "Sampling candidates");
            cval = dv(LMAX * CCAP, "Sampling candidates");
            cidx = (int*)dv(LMAX * CCAP, "Sampling candidates");
            ccnt = (int*)dv(LMAX, "Sampling candidates");
        }

        const size_t AQN = (size_t)std::max({ AH * AD, GKW, DFF, TOPK * FF });   // the widest quantized input a token (its experts' hidden rows)
        act.q = (int8_t*)dv(T2 * AQN / 4, "workspace: act.q");
        act.s = dv(T2 * AQN / 32, "workspace: act.s");
        bool need_min = false;
        for (const auto& kv : tc.model.t) {
            const int ca = cu_act(kv.second.type);
            if (ca > 0 && (ca & 0xff)) {
                need_min = true;
                break;
            }
        }
        act_need_min = need_min;
        act.m = need_min ? dv(T2 * AQN / 16, "workspace: act.m") : nullptr;
        wts = dv(A2, "workspace: wts");
        yd = dv(A2 * DL, "Expert output rows");
        ids = (int*)dv(A2, "workspace: ids");
        pos = (int*)dv(A2, "workspace: pos");
        rows = (int*)dv(A2, "workspace: rows");
        ng = (int*)dv(1, "workspace: ng");
        tiles = (int*)dv(2 + NE + A2 / 8, "workspace: tiles");
        gslot = (int*)dv(NE, "workspace: gslot");
        goff = (int*)dv(NE + 1, "workspace: goff");
        nmiss = (int*)dv(1, "workspace: nmiss");
        xstride = 0;
        if (xc)
            for (int l = l0; l < l1; l++)
                xstride = std::max(xstride, xc->L[l].bytes);
        if (xstride) {
            for (int b = 0; b < 2; b++) {
                xslab[b] = (uint8_t*)dv((SB * xstride + 3) / 4, "workspace: stream expert slab");
                xmap[b] = (int*)dv(NE, "workspace: stream expert map");
            }
            pos_s = (int*)dv(A2, "workspace: stream pos");
            nmiss_s = (int*)dv(1, "workspace: stream nmiss");
        }
        md = (Meta*)dv(sizeof(Meta) / 4, "workspace: md");
        if (R && md) {
            scratch_ptr = (uint8_t*)R;
            scratch_len = (size_t)((uint8_t*)md - (uint8_t*)R);
        }
        if (l1 == NL) {
            chist = (uint32_t*)dv(LMAX * CAND_BINS, "Sampling candidates");
            if (chist) {
                int d0 = 0;
                CK(cudaGetDevice(&d0));
                CK(cudaSetDevice(g->device));
                CK(cudaMemset(chist, 0, (size_t)LMAX * CAND_BINS * 4));
                CK(cudaSetDevice(d0));
            }
        }
        for (int l = l0; l < l1; l++)
            if (is_attn(l))
                L[l].iw = dv((size_t)IH * D, "indexer head weights");
        if (mtp_on()) {
            mtp.b.iw = dv((size_t)IH * D, "MTP indexer head weights");
            size_t moff = att_end;   // past hg (T2*2D) and att (q..o) inside gu
            alias(me, moff, T2 * D);
            alias(mx, moff, T2 * D);
            mh = dv(LMAX * (size_t)D, "MTP workspace: mh");
            mo = dv(LMAX * (size_t)D, "MTP workspace: mo");
            mrow = (int*)dv(T2, "MTP workspace: mrow");
            dids = (int*)dv((size_t)LMAX * depth, "MTP workspace: dids");
            dprob = dv((size_t)LMAX * depth, "MTP workspace: dprob");
            amx = dv((size_t)LMAX * ARGMAX_SCRATCH, "MTP workspace: amx");
            dslot_all = (int*)dv(NE, "MTP workspace: dslot_all");
            mm = (Meta*)dv(sizeof(Meta) / 4, "MTP workspace: mm");
            mq = (Meta*)dv(sizeof(Meta) / 4 * depth, "MTP workspace: mq");
        }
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
        const size_t head = last ? (LMAX + 2) * (size_t)NV + LMAX * (2 * CCAP + 1) + (g_mind.ready ? Mind::STEP * (size_t)DR : 0) +
                                       T2 * (D + 1) + 2 * (size_t)LMAX * qfn::mtp_depth + 2 * (size_t)LMAX * (TOPK + DL)   // (the MTP pass's)
                                 : 0;
        return (T2 * (DR + DL * 2 + 3 * TOPK * NL) + (size_t)NL * HOST_T * DL + head) * 4 + (last ? 2 + qfn::mtp_depth : 1) * sizeof(Meta) +
               2 * (SB * MAX_XBYTES + (size_t)NE * 4) + (4u << 20);
    }

    void init(Space* vram, Space* sspace, Space* pinned, const Model* share) {
        auto& m = tc.model;
        eps = (float)m.hpf("mistral5n.rms_eps");
        leps = (float)m.hpf("mistral5n.indexer.norm_eps");
        rscale = (float)m.hpf("mistral5n.expert_weights_scale");
        clamp = (float)m.hpf("mistral5n.relu2_clamp");

        for (int l = l0; l < l1; l++) {
            const string b = "blk." + to_string(l) + ".";
            Layer& lw = L[l];
            lw.attn_norm = w(b + "attn_norm.weight");
            lw.ar = w(b + "attn_read");
            lw.aw = w(b + "attn_write");
            lw.ak = w(b + "attn_retain");
            lw.wo = w(b + "attn_output.weight");
            lw.mix_edit = tc.edit(l, "attn");
            lw.ffn_edit = tc.edit(l, "ffn");
            if (is_attn(l)) {
                lw.q = w(b + "attn_q.weight");
                lw.k = w(b + "attn_k.weight");
                lw.v = w(b + "attn_v.weight");
                lw.iqn_w = w(b + "idx_q_norm.weight");
                lw.iqn_b = w(b + "idx_q_norm.bias");
                lw.iq = w(b + "idx_q.weight");
                lw.ik = w(b + "idx_k.weight");
                lw.ikn_w = w(b + "idx_k_norm.weight");
                lw.ikn_b = w(b + "idx_k_norm.bias");
            } else {
                lw.wq = w(b + "gdp_q.weight");
                lw.wk = w(b + "gdp_k.weight");
                lw.wv = w(b + "gdp_v.weight");
                lw.cq = w(b + "gdp_q_conv.weight");
                lw.ck = w(b + "gdp_k_conv.weight");
                lw.cv = w(b + "gdp_v_conv.weight");
                lw.wa = w(b + "gdp_decay.weight");
                lw.wb = w(b + "gdp_beta.weight");
                lw.alog = w(b + "gdp_a_log");
                lw.dtb = w(b + "gdp_dt_bias");
                lw.wg = w(b + "gdp_gate.weight");
                lw.onorm = w(b + "gdp_norm.weight");
            }
            if (FFNS[l] != '.') {
                lw.ffn_norm = w(b + "ffn_norm.weight");
                lw.fr = w(b + "ffn_read");
                lw.fw = w(b + "ffn_write");
                lw.fk = w(b + "ffn_retain");
            }
            if (is_dense(l)) {
                lw.up = w(b + "ffn_up.weight");
                lw.down = w(b + "ffn_down.weight");
            } else if (is_moe(l)) {
                lw.short_norm = w(b + "ffn_short_norm.weight");
                lw.sr = w(b + "ffn_short_read");
                lw.router = w(b + "ffn_gate_inp.weight");
                lw.bias = w(b + "exp_probs_b.bias");
                lw.ldown = w(b + "ffn_latent_down.weight");
                lw.lnorm = w(b + "ffn_latent_norm.weight");
                lw.lup = w(b + "ffn_latent_up.weight");
                lw.sh_up = w(b + "ffn_up_shexp.weight");
                lw.sh_down = w(b + "ffn_down_shexp.weight");
            }
        }

        if (l1 == NL) {
            out_norm = w("output_norm.weight");
            out_read = w("output_read");
            out = w("output.weight");
            float r[NR];
            m.get("output_read").read(0, sizeof r, r);
            for (int s = 0; s < NR; s++)
                mixc[s] = 1 / (1 + std::exp(-r[s]));
        }

        // the MTP layer's weights (its manifest, joined to the model's: its experts with the dense weights, TensorCache::nextn)
        has_mtp = mtp_on() && m.find("mtp.eh_proj.weight");
        if (has_mtp) {
            const string b = "mtp.blk.0.";
            Layer& lw = mtp.b;
            mtp.enorm = w("mtp.enorm.weight");
            mtp.hnorm = w("mtp.hnorm.weight");
            mtp.eh = w("mtp.eh_proj.weight");
            mtp.norm = w("mtp.norm.weight");
            lw.attn_norm = w(b + "attn_norm.weight");
            lw.q = w(b + "attn_q.weight");
            lw.k = w(b + "attn_k.weight");
            lw.v = w(b + "attn_v.weight");
            lw.wo = w(b + "attn_output.weight");
            lw.iqn_w = w(b + "idx_q_norm.weight");
            lw.iqn_b = w(b + "idx_q_norm.bias");
            lw.iq = w(b + "idx_q.weight");
            lw.ik = w(b + "idx_k.weight");
            lw.ikn_w = w(b + "idx_k_norm.weight");
            lw.ikn_b = w(b + "idx_k_norm.bias");
            lw.ffn_norm = w(b + "ffn_norm.weight");
            lw.short_norm = w(b + "ffn_short_norm.weight");
            lw.router = w(b + "ffn_gate_inp.weight");
            lw.bias = w(b + "exp_probs_b.bias");
            lw.ldown = w(b + "ffn_latent_down.weight");
            lw.lnorm = w(b + "ffn_latent_norm.weight");
            lw.lup = w(b + "ffn_latent_up.weight");
            lw.sh_up = w(b + "ffn_up_shexp.weight");
            lw.sh_down = w(b + "ffn_down_shexp.weight");
            if (tc.find(b + "ffn_up_exps.weight")) {
                mtp.up = w(b + "ffn_up_exps.weight");
                mtp.down = w(b + "ffn_down_exps.weight");
                mtp.exp_cpu = false;
            } else {
                const Tensor& tu = m.get(b + "ffn_up_exps.weight");
                const Tensor& td = m.get(b + "ffn_down_exps.weight");
                mtp.exp_cpu = true;
                mtp.exp_tg = tu.type;
                mtp.exp_td = td.type;
                mtp.exp_ldg = tu.nb1();
                mtp.exp_ldd = td.nb1();
                if (!share) {
                    const double t0 = now_ns() / 1e9;
                    mtp.up_dram.resize(tu.size);
                    mtp.dn_dram.resize(td.size);
                    if (!tu.read(0, tu.size, mtp.up_dram.data()) || !td.read(0, td.size, mtp.dn_dram.data())) {
                        fprintf(stderr, "MTP: failed reading CPU expert weights\n");
                        exit(1);
                    }
                    mtp.up_ptr = mtp.up_dram.data();
                    mtp.dn_ptr = mtp.dn_dram.data();
                    printf("MTP experts preloaded to DRAM: %.2f GiB in %.2f s\n", (tu.size + td.size) / (double)(1ull << 30), now_ns() / 1e9 - t0);
                }
                mtp_out_tmp.resize((size_t)LMAX * TOPK * DL);
                const int at_e = cpug::act_type(mtp.exp_tg, DL);
                mtp_axe.resize((size_t)LMAX * cpug::row_bytes(at_e, DL) + 64);
            }
        }

        buffers(space_dv(vram));
        if (share)
            share_state(*share);
        else
            state_buffers(space_dv(sspace));
        if (has_mtp && depth > 1 && !share) {   // the chain's draft embeddings: token_embd as it is (Q8_0), the GPU reads a row a draft
            const Tensor& te = m.get("token_embd.weight");
            void* p = nullptr;
            CK(cudaHostAlloc(&p, te.size + 16, cudaHostAllocPortable | cudaHostAllocMapped));
            if (te.type != fb::T_Q8_0 || te.ne[0] != D || !te.read(0, te.size, p)) {
                fprintf(stderr, "MTP: token_embd is not a Q8_0 table of %d-wide rows\n", D);
                exit(1);
            }
            embq = (const uint8_t*)p;
        }

        // the indexer's head weights, scaled by 1 / sqrt(heads * head size) once
        int d0 = 0;
        CK(cudaGetDevice(&d0));
        CK(cudaSetDevice(g->device));
        auto head_weights = [&](const string& name, float* iw) {
            vector<float> h((size_t)IH * D);
            m.get(name).read(0, h.size() * 4, h.data());
            for (float& v : h)
                v /= std::sqrt((float)(IH * ID));
            CK(cudaMemcpy(iw, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        };
        for (int l = l0; l < l1; l++)
            if (is_attn(l))
                head_weights("blk." + to_string(l) + ".idx_w.weight", L[l].iw);
        if (has_mtp) {
            head_weights("mtp.blk.0.idx_w.weight", mtp.b.iw);
            vector<int> id(NE);
            for (int i = 0; i < NE; i++)
                id[i] = mtp.exp_cpu ? -1 : i;
            CK(cudaMemcpy(dslot_all, id.data(), NE * 4, cudaMemcpyHostToDevice));
        }
        CK(cudaSetDevice(d0));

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
        hxf = hp(T2 * DL, "staging: hxf");
        hxf_s = hp((size_t)NL * HOST_T * DL, "staging: hxf_s");
        hyr = hp(T2 * DL, "staging: hyr");
        if (l1 == NL) {
            hlogits = hp((LMAX + 2) * (size_t)NV, "staging: hlogits");
            hcval = hp(LMAX * CCAP, "staging: sampling candidates");
            hcidx = (int*)hp(LMAX * CCAP, "staging: sampling candidates");
            hccnt = (int*)hp(LMAX, "staging: sampling candidates");
            if (g_mind.ready)
                hmind = hp(Mind::STEP * (size_t)DR, "staging: Residual view");
        }
        const size_t A2 = a2();
        hwts = hp(A2 * NL, "staging: hwts");
        hids = (int*)hp(A2 * NL, "staging: hids");
        hpos = (int*)hp(A2 * NL, "staging: hpos");
        hm = (Meta*)hp(sizeof(Meta) / 4, "staging: hm");
        if (xstride) {
            for (int b = 0; b < 2; b++) {
                hxslab[b] = (uint8_t*)pinned->alloc(SB * xstride, "staging: stream experts", 256);
                hxmap[b] = (int*)hp(NE, "staging: stream map");
                if (!hxslab[b]) {
                    fprintf(stderr, "pinned space full (stream experts)\n");
                    exit(1);
                }
            }
        }
        if (has_mtp) {
            hmm = (Meta*)hp(sizeof(Meta) / 4, "staging: MTP meta");
            hmq = (Meta*)hp(sizeof(Meta) / 4 * depth, "staging: MTP meta");
            hmrow = (int*)hp(T2, "staging: MTP rows");
            hme = hp(T2 * D, "staging: MTP embeddings");
            hdids = (int*)hp((size_t)LMAX * depth, "staging: drafts");
            hdprob = hp((size_t)LMAX * depth, "staging: drafts");
            if (mtp.exp_cpu) {
                hmtp_ids = (int*)hp((size_t)LMAX * TOPK, "staging: MTP cpu ids");
                hmtp_wts = hp((size_t)LMAX * TOPK, "staging: MTP cpu wts");
                hmtp_zl = hp((size_t)LMAX * DL, "staging: MTP cpu zl");
                hmtp_yr = hp((size_t)LMAX * DL, "staging: MTP cpu yr");
            }
        }
    }

    // zero a slot's recurrent state, every buffer of a drafting slot (the KV pages need no reset: attention reads only
    // positions written before)
    void reset(int slot, cudaStream_t st) {
        const size_t b = sbuf_first(slot, n2, nc(), nbuf), n = sbuf_count(slot, n2, nc(), nbuf);
        if (sS)
            CK(cudaMemsetAsync((uint8_t*)S + b * sS * sbytes(), 0, n * sS * sbytes(), st));
        if (sC)
            CK(cudaMemsetAsync(ctail + b * sC, 0, n * sC * 4, st));
    }

    // ---- CUDA graphs: keys block * 8 + job (0 mixer, 1 route, 2 experts, 3 combine), the head NL * 8 (6: with sampling
    // candidates), the MTP pass mtp_key()

    void clear_graphs() { graphs.clear(); }

    void run(int key, int T, cudaStream_t st, const function<void(cudaStream_t)>& f) {
        if (T > graph_max) {
            f(st);
            return;
        }

        graphs.run((uint64_t)key << 16 | T, st, f, key >= 65536 ? 65536 : key % 1024);
    }

    bool staged(int T) const { return stage && T <= HOST_T; }
    float* hxf_at(int l, int T) const { return T <= HOST_T ? hxf_s + (size_t)l * HOST_T * DL : hxf; }

    void prepare_graphs(int T, cudaStream_t st) {
        graphs.preparing = true;
        stage = false;
        for (int l = l0; l < l1; l++)
            stage |= (int)xc->L[l].ex.size() < NE;
        const bool fuse = staged(T);
        for (int l = l0; l < l1; l++) {
            if (is_moe(l)) {
                if (fuse && l > l0 && is_moe(l - 1))
                    run(l * 8 + 4, T, st, [&](cudaStream_t q) {
                        combine(l - 1, T, q);
                        route(l, T, q, true);
                    });
                else if (fuse && l > l0 && FFNS[l - 1] == '.')
                    run(l * 8 + 5, T, st, [&](cudaStream_t q) {
                        mixer(l - 1, T, q);
                        route(l, T, q, true);
                    });
                else
                    run(l * 8 + 1, T, st, [&](cudaStream_t q) { route(l, T, q, staged(T)); });
                if (fuse) {
                    run(l * 8 + 6, T, st, [&](cudaStream_t q) {
                        mixer(l, T, q);
                        shared_moe(l, T, q);
                    });
                } else {
                    run(l * 8, T, st, [&](cudaStream_t q) { mixer(l, T, q); });
                    run(l * 8 + 2, T, st, [&](cudaStream_t q) { shared_moe(l, T, q); });
                }
                if (!(fuse && l + 1 < l1 && is_moe(l + 1)))
                    run(l * 8 + 3, T, st, [&](cudaStream_t q) { combine(l, T, q); });
            } else if (FFNS[l] == '.') {
                if (!(fuse && l + 1 < l1 && is_moe(l + 1)))
                    run(l * 8, T, st, [&](cudaStream_t q) { mixer(l, T, q); });
            } else if (fuse) {
                run(l * 8 + 7, T, st, [&](cudaStream_t q) {
                    mixer(l, T, q);
                    route(l, T, q, false);
                    combine(l, T, q);
                });
            } else {
                run(l * 8, T, st, [&](cudaStream_t q) { mixer(l, T, q); });
                run(l * 8 + 1, T, st, [&](cudaStream_t q) { route(l, T, q, staged(T)); });
                run(l * 8 + 3, T, st, [&](cudaStream_t q) { combine(l, T, q); });
            }
        }

        if (l1 == NL && T <= LMAX) {
            run(NL * 8, T, st, [&](cudaStream_t q) { head(T, q); });
            run(NL * 8 + 6, T, st, [&](cudaStream_t q) { head_cand(T, q); });
        }
        if (has_mtp) {
            mtp_rows = T;
            if (mtp.exp_cpu) {
                for (mtp_drafts = std::min({ T, n2, depth > 1 ? qfn::mtp_chain : LMAX }); mtp_drafts >= 0; mtp_drafts--) {
                    run(mtp_key_pre(0), T, st, [&](cudaStream_t q) { mtp_pre(0, q); });
                    if (mtp_drafts > 0 && T == mtp_drafts) {
                        for (int lv = 0; lv < depth; lv++) {
                            if (lv > 0)
                                run(mtp_key_pre(lv), mtp_drafts, st, [&](cudaStream_t q) { mtp_pre(lv, q); });
                            run(mtp_key_mid(lv), mtp_drafts, st, [&](cudaStream_t q) { mtp_attn_sh(lv, q); });
                            run(mtp_key_post(lv), mtp_drafts, st, [&](cudaStream_t q) { mtp_post(lv, q); });
                        }
                    }
                }
            } else {
                for (mtp_levels = depth; mtp_levels >= 1; mtp_levels = mtp_levels > 1 ? 1 : 0)   // with the chain, without
                    for (mtp_drafts = std::min({ T, n2, mtp_levels > 1 ? qfn::mtp_chain : LMAX }); mtp_drafts >= (mtp_levels > 1 ? 1 : 0);
                         mtp_drafts--)
                        run(mtp_key(), T, st, [&](cudaStream_t q) { mtp_layer(q); });
            }
            mtp_rows = mtp_drafts = 0;
            mtp_levels = 1;
        }

        graphs.preparing = false;
    }

    // ---- GPU pieces

    // Y[M][N] = X[M][K] W^T, as glm::Model::gemm
    void gemm(const Wt& wt, const float* X, float* Y, int M, cudaStream_t st, const Wt* prev = nullptr) {
        if (wt.type == fb::T_BF16 && M <= (wt.K < 1024 ? 8 : 4) && op_gemvb(wt.p, wt.N, Y, nullptr, 0, nullptr, X, M, wt.K, st))
            return;
        if (wt.type == fb::T_F32 || wt.type == fb::T_F16 || wt.type == fb::T_BF16) {
            const int ft = wt.type == fb::T_F32 ? 0 : wt.type == fb::T_F16 ? 1 : 2;
            if (wt.K < 1024 ? M > 8 : M > 16 && wt.N > 32 && wt.N * M > 12000)
                op_gemmf(wt.p, ft, X, Y, M, wt.N, wt.K, 1, st);
            else
                op_gemvf(wt.p, ft, X, Y, M, wt.N, wt.K, st, 1024);
            return;
        }

        const auto fl = [](int t) { return t == fb::T_F32 || t == fb::T_F16 || t == fb::T_BF16; };
        if (!prev || fl(prev->type) || prev->K != wt.K || cu_act(prev->type) != cu_act(wt.type))
            cu_quant(wt.type, X, M, wt.K, act);   // every K is a multiple of 256
        cu_gemm(wt.type, wt.p, wt.ld, act, Y, M, wt.N, wt.K, M <= 8 ? CU_GEMV : M <= 32 ? CU_MMA32 : CU_MMA);
    }

    static const float* fp(const Wt& t) { return (const float*)t.p; }
    static bool is_q8_act(const Wt& t) { return cu_act(t.type) == (32 << 8); }
    void gemm_preq(const Wt& wt, float* Y, int M) {
        cu_gemm(wt.type, wt.p, wt.ld, act, Y, M, wt.N, wt.K, M <= 8 ? CU_GEMV : M <= 32 ? CU_MMA32 : CU_MMA);
    }

    // block l's mixer between its read and write (a MoE block's shortcut read already ran in route() before mixer)
    void mixer(int l, int T, cudaStream_t st, int maxp = -1) {
        Layer& lw = L[l];
        const Wt& w0 = is_attn(l) ? lw.q : lw.wq;
        const bool preq = is_q8_act(w0);
        if (preq)
            m5n_read_q8(R, fp(lw.ar), fp(lw.attn_norm), eps, x, act.q, act.s, T, st);
        else
            m5n_read(R, fp(lw.ar), fp(lw.attn_norm), eps, x, T, st);
        if (is_attn(l))
            attention(l, T, st, preq, maxp);
        else
            gdp(l, T, st, preq);
        m5n_write(R, y, nullptr, fp(lw.aw), fp(lw.ak), T, st);
    }

    void gdp(int l, int T, cudaStream_t st, bool preq = false) {
        Layer& lw = L[l];
        const int gi = gdp_before(l) - gdp_before(l0);   // this stage's GDP layer
        float* tail = ctail + (size_t)gi * 3 * GC;
        void* Sl = (uint8_t*)S + (size_t)gi * GS * sbytes();
        if (preq && T <= 8 && lw.wq.type == lw.wk.type && lw.wq.type == lw.wv.type && lw.wq.type == lw.wg.type) {
            cu_gemv_multi(lw.wq.type, { { lw.wq.p, lw.wk.p, lw.wv.p, lw.wg.p }, { gq, gk, gv, gz }, { lw.wq.N, lw.wk.N, lw.wv.N, lw.wg.N } },
                          lw.wq.ld, act, T, lw.wq.K);
        } else {
            if (preq)
                gemm_preq(lw.wq, gq, T);
            else
                gemm(lw.wq, x, gq, T, st);
            gemm(lw.wk, x, gk, T, st, &lw.wq);
            gemm(lw.wv, x, gv, T, st, &lw.wk);
            gemm(lw.wg, x, gz, T, st, &lw.wv);
        }
        if (T <= 8 && lw.wa.type == fb::T_F32 && lw.wb.type == fb::T_F32) {
            m5n_gemvf2(fp(lw.wa), lw.wa.N, ga, fp(lw.wb), lw.wb.N, gb, x, T, lw.wa.K, st);
        } else {
            gemm(lw.wa, x, ga, T, st);
            gemm(lw.wb, x, gb, T, st);
        }
        const bool fast_gdp = T >= 64 && T > graph_max && hm->nseg == 1 && hm->ckpt[0] < 0;
        m5n_gdp_prep(gq, gk, gv, tail, sC, fp(lw.cq), fp(lw.ck), fp(lw.cv), T, md, st, fast_gdp ? y : nullptr);
        m5n_gdp(gq, gk, gv, ga, gb, fp(lw.alog), fp(lw.dtb), Sl, sfmt, sS, go, T, md, st, fast_gdp ? yd : nullptr);
        if (is_q8_act(lw.wo)) {
            m5n_gate_norm_q8(go, gz, fp(lw.onorm), eps, act.q, act.s, T, st);
            gemm_preq(lw.wo, y, T);
        } else {
            m5n_gate_norm(go, gz, fp(lw.onorm), eps, go, T, st);
            gemm(lw.wo, go, y, T, st);
        }
        op_edit(y, D, lw.mix_edit, T, D, st);
    }

    void* pages(int l) const { return (uint8_t*)kvp + (size_t)(attn_before(l) - attn_before(l0)) * npage * M5N_PAGE * kv_bytes(kvt); }

    void attention(int l, int T, cudaStream_t st, bool preq = false, int maxp = -1) {
        Layer& lw = L[l];
        void* pg = pages(l);
        if (preq && T <= 8 && lw.q.type == lw.k.type && lw.q.type == lw.v.type && lw.q.type == lw.ik.type) {
            cu_gemv_multi(lw.q.type, { { lw.q.p, lw.k.p, lw.v.p, lw.ik.p }, { q, kk, vv, ikb }, { lw.q.N, lw.k.N, lw.v.N, lw.ik.N } },
                          lw.q.ld, act, T, lw.q.K);
        } else {
            if (preq)
                gemm_preq(lw.q, q, T);
            else
                gemm(lw.q, x, q, T, st);
            gemm(lw.k, x, kk, T, st, &lw.q);
            gemm(lw.v, x, vv, T, st, &lw.k);
            gemm(lw.ik, x, ikb, T, st, &lw.v);
        }
        m5n_layernorm(ikb, fp(lw.ikn_w), fp(lw.ikn_b), ikb, T, ID, leps, st);
        m5n_kv_put(kk, vv, ikb, pg, kvt, T, md, st);

        // the indexer's picks of the queries past 2048 positions (skipped completely when max_pos < ITOP; tight cap on prefill)
        const int mp = maxp >= 0 ? maxp : ((T > graph_max && hm->nseg == 1) ? hm->pos[T - 1] : CTX - 1);
        if (mp >= ITOP) {
            if (is_q8_act(lw.iq)) {
                m5n_layernorm_q8(x, fp(lw.iqn_w), fp(lw.iqn_b), act.q, act.s, T, D, leps, st);
                gemm_preq(lw.iq, iq, T);
            } else {
                m5n_layernorm(x, fp(lw.iqn_w), fp(lw.iqn_b), xn, T, D, leps, st);
                gemm(lw.iq, xn, iq, T, st);
            }
            if (T <= 8)
                m5n_gemvf2(lw.iw, IH, iwt, nullptr, 0, nullptr, x, T, D, st);
            else
                op_gemvf(lw.iw, 0, x, iwt, T, IH, D, st, 1024);
            const int qc = super_active ? QC_SUP : QC;
            const int icap = std::min(CTX, (mp + 1 + 31) & ~31);
            for (int t0 = 0; t0 < T; t0 += qc) {
                const int nq = std::min(qc, T - t0);
                m5n_idx_score(iq, iwt, pg, kvt, isc, icap, t0, nq, md, st);
                m5n_idx_top(isc, icap, sel, t0, nq, md, st);
            }
        }

        m5n_attn(q, pg, sel, kvt, o, part, T, md, st);
        gemm(lw.wo, o, y, T, st);
        op_edit(y, D, lw.mix_edit, T, D, st);
    }

    // block l's shortcut routing & latent projection (runs BEFORE mixer() on MoE blocks so CPU experts & H2D overlap
    // with mixer + shared expert + GPU experts), or a dense block's full FFN (after mixer)
    void route(int l, int T, cudaStream_t st, bool host = false) {
        Layer& lw = L[l];
        if (FFNS[l] == '.')
            return;
        if (is_dense(l)) {
            if (is_q8_act(lw.up)) {
                m5n_read_q8(R, fp(lw.fr), fp(lw.ffn_norm), eps, nullptr, act.q, act.s, T, st);
                gemm_preq(lw.up, hg, T);
            } else {
                m5n_read(R, fp(lw.fr), fp(lw.ffn_norm), eps, xf, T, st);
                gemm(lw.up, xf, hg, T, st);
            }
            if (is_q8_act(lw.down)) {
                m5n_relu2_q8(hg, act.q, act.s, (size_t)T * DFF, clamp, st);
                gemm_preq(lw.down, ys, T);
            } else {
                m5n_relu2(hg, hg, (size_t)T * DFF, clamp, st);
                gemm(lw.down, hg, ys, T, st);
            }
            op_edit(ys, D, lw.ffn_edit, T, D, st);
            return;
        }

        const bool preq = is_q8_act(lw.ldown);
        if (preq)
            m5n_read_q8(R, fp(lw.sr), fp(lw.short_norm), eps, xs, act.q, act.s, T, st);
        else
            m5n_read(R, fp(lw.sr), fp(lw.short_norm), eps, xs, T, st);
        if (T <= 8 && lw.router.type == fb::T_F32)
            m5n_gemvf2(fp(lw.router), lw.router.N, lg, nullptr, 0, nullptr, xs, T, lw.router.K, st);
        else
            gemm(lw.router, xs, lg, T, st);
        m5n_route(lg, fp(lw.bias), rscale, T, ids, wts, xc->L[l].dslot, ng, gslot, goff, rows, pos, nmiss, st);
        if (preq)
            gemm_preq(lw.ldown, zl, T);
        else
            gemm(lw.ldown, xs, zl, T, st, &lw.router);
        if (host) {
            const size_t o = l * a2();
            const int A = T * TOPK;
            op_copies({ { hids + o, hwts + o, hpos + o, hxf_at(l, T) }, { ids, wts, pos, zl }, { A, A, A, T * DL } }, st);
        }
    }

    // post-mixer GPU FFN work for a MoE block: shared expert + resident GPU experts (overlapped with CPU experts)
    void shared_moe(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        if (is_q8_act(lw.sh_up)) {
            m5n_read_q8(R, fp(lw.fr), fp(lw.ffn_norm), eps, nullptr, act.q, act.s, T, st);
            gemm_preq(lw.sh_up, hg, T);
        } else {
            m5n_read(R, fp(lw.fr), fp(lw.ffn_norm), eps, xf, T, st);
            gemm(lw.sh_up, xf, hg, T, st);
        }
        if (is_q8_act(lw.sh_down)) {
            m5n_relu2_q8(hg, act.q, act.s, (size_t)T * FF, clamp, st);
            gemm_preq(lw.sh_down, ys, T);
        } else {
            m5n_relu2(hg, hg, (size_t)T * FF, clamp, st);
            gemm(lw.sh_down, hg, ys, T, st);
        }
        op_edit(ys, D, lw.ffn_edit, T, D, st);
        if (!xc->L[l].ex.empty())
            moe(l, T, st);
    }

    // the resident experts of block l, in the latent: up (no gate), relu2, down
    void moe(int l, int T, cudaStream_t st) {
        const XCache::Layer& xl = xc->L[l];
        const int A = T * TOPK, gmax = std::min({ A, (int)xl.ex.size(), NE });
        const uint8_t* wd = xl.slab + FF * xl.ldg;
        const bool mma = T >= MMA_T;   // many rows an expert: each expert's weights read once, on the tensor cores
        cu_quant(xl.tg, zl, T, DL, act, mma ? CU_GROUPED : CU_AUTO);
        if (mma) {
            cu_mma_tiles(xl.tg, DL, ng, goff, gmax, tiles);
            cu_mma_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, tiles, gslot, goff, rows, gmax, A, act, gu, FF, DL);
        } else {
            cu_gemv_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, act, gu, FF, DL);
        }
        if (cu_act(xl.td) == (32 << 8) && !(mma && cu_fp4(xl.td, FF))) {
            m5n_relu2_moe_q8(gu, act.q, act.s, ng, goff, A, FF, clamp, st);
        } else {
            m5n_relu2(gu, hh, (size_t)A * FF, clamp, st);
            cu_quant(xl.td, hh, A, FF, act, mma ? CU_GROUPED : CU_AUTO);
        }
        if (mma && cu_fp4(xl.td, FF) != cu_fp4(xl.tg, DL))
            cu_mma_tiles(xl.td, FF, ng, goff, gmax, tiles);
        if (mma)
            cu_mma_grouped(xl.td, wd, xl.ldd, xl.bytes, tiles, gslot, goff, nullptr, gmax, A, act, yd, DL, FF);
        else
            cu_gemv_grouped(xl.td, wd, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, act, yd, DL, FF);
        m5n_moe_gather(yd, pos, wts, yg, T, st);
    }

    // one streamed batch of cnt missed experts in xslab[buf] (A_b active routed rows), accumulated into yg
    void moe_stream(int l, int T, int buf, int cnt, int A_b, bool accum, cudaStream_t st) {
        const XCache::Layer& xl = xc->L[l];
        const int gmax = std::min(cnt, NE);
        const uint8_t* slab = xslab[buf];
        const uint8_t* wd = slab + FF * xl.ldg;
        const bool mma = T >= MMA_T;
        m5n_moe_plan(ids, xmap[buf], T, ng, gslot, goff, rows, pos_s, nmiss_s, st);
        cu_quant(xl.tg, zl, T, DL, act, mma ? CU_GROUPED : CU_AUTO);
        if (mma) {
            cu_mma_tiles(xl.tg, DL, ng, goff, gmax, tiles);
            cu_mma_grouped(xl.tg, slab, xl.ldg, xl.bytes, tiles, gslot, goff, rows, gmax, A_b, act, gu, FF, DL);
        } else {
            cu_gemv_grouped(xl.tg, slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, act, gu, FF, DL);
        }
        if (cu_act(xl.td) == (32 << 8) && !(mma && cu_fp4(xl.td, FF))) {
            m5n_relu2_moe_q8(gu, act.q, act.s, ng, goff, A_b, FF, clamp, st);
        } else {
            m5n_relu2(gu, gu, (size_t)A_b * FF, clamp, st);
            cu_quant(xl.td, gu, A_b, FF, act, mma ? CU_GROUPED : CU_AUTO);
        }
        if (mma && cu_fp4(xl.td, FF) != cu_fp4(xl.tg, DL))
            cu_mma_tiles(xl.td, FF, ng, goff, gmax, tiles);
        if (mma)
            cu_mma_grouped(xl.td, wd, xl.ldd, xl.bytes, tiles, gslot, goff, nullptr, gmax, A_b, act, yd, DL, FF);
        else
            cu_gemv_grouped(xl.td, wd, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, act, yd, DL, FF);
        m5n_moe_gather(yd, pos_s, wts, yg, T, st, accum);
    }

    // Super-batch helpers: shared expert writes (R*retain + write*ys) in place; resident moe runs separately before H2D;
    // combine adds (write*yl) in place.
    void shared_only_super(int l, int tk, cudaStream_t st) {
        Layer& lw = L[l];
        if (is_q8_act(lw.sh_up)) {
            m5n_read_q8(R, fp(lw.fr), fp(lw.ffn_norm), eps, nullptr, act.q, act.s, tk, st);
            gemm_preq(lw.sh_up, hg, tk);
        } else {
            m5n_read(R, fp(lw.fr), fp(lw.ffn_norm), eps, xf, tk, st);
            gemm(lw.sh_up, xf, hg, tk, st);
        }
        if (is_q8_act(lw.sh_down)) {
            m5n_relu2_q8(hg, act.q, act.s, (size_t)tk * FF, clamp, st);
            gemm_preq(lw.sh_down, ys, tk);
        } else {
            m5n_relu2(hg, hg, (size_t)tk * FF, clamp, st);
            gemm(lw.sh_down, hg, ys, tk, st);
        }
        op_edit(ys, D, lw.ffn_edit, tk, D, st);
        m5n_write(R, ys, nullptr, fp(lw.fw), fp(lw.fk), tk, st);
    }

    void res_moe_super(int l, int tk, cudaStream_t st) {
        if (!xc->L[l].ex.empty()) {
            int* saved_pos = pos;
            pos = pos_s;   // keep sup.pos_s_all untouched while to_cpu copies it to host!
            m5n_moe_plan(ids, xc->L[l].dslot, tk, ng, gslot, goff, rows, pos_s, nmiss, st);
            moe(l, tk, st);
            pos = saved_pos;
        }
    }

    // Full-T_S resident MoE for resident slots [slot_lo, slot_hi) (reads each resident expert ONCE instead of 16x!)
    void res_moe_super_range(int l, int T_S, int slot_lo, int slot_hi, int A_b, bool accum, cudaStream_t st) {
        const XCache::Layer& xl = xc->L[l];
        const int gmax = std::min(slot_hi - slot_lo, NE);
        const uint8_t* wd = xl.slab + FF * xl.ldg;
        m5n_moe_plan_range(sup.ids_s, xl.dslot, T_S, slot_lo, slot_hi, ng, gslot, goff, rows, pos_s, nmiss_s, st);
        cu_mma_tiles(xl.tg, DL, ng, goff, gmax, tiles);
        cu_mma_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, tiles, gslot, goff, rows, gmax, A_b, sup.act_zl, gu, FF, DL);
        if (cu_act(xl.td) == (32 << 8) && !cu_fp4(xl.td, FF)) {
            m5n_relu2_moe_q8(gu, act.q, act.s, ng, goff, A_b, FF, clamp, st);
        } else {
            m5n_relu2(gu, gu, (size_t)A_b * FF, clamp, st);
            cu_quant(xl.td, gu, A_b, FF, act, CU_GROUPED);
        }
        if (cu_fp4(xl.td, FF) != cu_fp4(xl.tg, DL))
            cu_mma_tiles(xl.td, FF, ng, goff, gmax, tiles);
        cu_mma_grouped(xl.td, wd, xl.ldd, xl.bytes, tiles, gslot, goff, nullptr, gmax, A_b, act, yd, DL, FF);
        m5n_moe_gather(yd, pos_s, sup.wts_s, sup.yg_s, T_S, st, accum);
    }

    void moe_stream_super(int l, int T_S, int buf, int cnt, int A_b, bool accum, cudaStream_t st) {
        const XCache::Layer& xl = xc->L[l];
        const int gmax = std::min(cnt, NE);
        const uint8_t* slab = sup.xslab_r[buf];
        const uint8_t* wd = slab + FF * xl.ldg;
        m5n_moe_plan(sup.ids_s, sup.xmap_r[buf], T_S, ng, gslot, goff, rows, pos_s, nmiss_s, st);
        cu_mma_tiles(xl.tg, DL, ng, goff, gmax, tiles);
        cu_mma_grouped(xl.tg, slab, xl.ldg, xl.bytes, tiles, gslot, goff, rows, gmax, A_b, sup.act_zl, gu, FF, DL);
        if (cu_act(xl.td) == (32 << 8) && !cu_fp4(xl.td, FF)) {
            m5n_relu2_moe_q8(gu, act.q, act.s, ng, goff, A_b, FF, clamp, st);
        } else {
            m5n_relu2(gu, gu, (size_t)A_b * FF, clamp, st);
            cu_quant(xl.td, gu, A_b, FF, act, CU_GROUPED);
        }
        if (cu_fp4(xl.td, FF) != cu_fp4(xl.tg, DL))
            cu_mma_tiles(xl.td, FF, ng, goff, gmax, tiles);
        cu_mma_grouped(xl.td, wd, xl.ldd, xl.bytes, tiles, gslot, goff, nullptr, gmax, A_b, act, yd, DL, FF);
        m5n_moe_gather(yd, pos_s, sup.wts_s, sup.yg_s, T_S, st, accum);
    }

    void combine_super(int l, int tk, int t0, cudaStream_t st, bool has_yg) {
        Layer& lw = L[l];
        if (is_q8_act(lw.lup)) {
            m5n_latent_norm_q8(has_yg ? yg : nullptr, hyr + (size_t)t0 * DL, nmiss, fp(lw.lnorm), eps, act.q, act.s, tk, st);
            gemm_preq(lw.lup, yl, tk);
        } else {
            m5n_latent_norm(has_yg ? yg : nullptr, hyr + (size_t)t0 * DL, nmiss, fp(lw.lnorm), eps, rn, tk, st);
            gemm(lw.lup, rn, yl, tk, st);
        }
        op_edit(yl, D, lw.ffn_edit, tk, D, st);
        m5n_write(R, yl, nullptr, fp(lw.fw), nullptr, tk, st);
    }

    // the FFN's write: a dense block's output, or the MoE's (the routed latent, resident and CPU, normed and projected up,
    // plus the shared expert)
    void combine(int l, int T, cudaStream_t st, bool streamed = false) {
        Layer& lw = L[l];
        if (is_dense(l)) {
            m5n_write(R, ys, nullptr, fp(lw.fw), fp(lw.fk), T, st);
        } else if (is_moe(l)) {
            if (is_q8_act(lw.lup)) {
                m5n_latent_norm_q8((!xc->L[l].ex.empty() || streamed) ? yg : nullptr, hyr, nmiss, fp(lw.lnorm), eps, act.q, act.s, T, st);
                gemm_preq(lw.lup, yl, T);
            } else {
                m5n_latent_norm((!xc->L[l].ex.empty() || streamed) ? yg : nullptr, hyr, nmiss, fp(lw.lnorm), eps, rn, T, st);
                gemm(lw.lup, rn, yl, T, st);
            }
            op_edit(yl, D, lw.ffn_edit, T, D, st);
            m5n_write(R, yl, ys, fp(lw.fw), fp(lw.fk), T, st);
        }
        // FB_M5N_DUMP=<prefix> (with --graphs 0): the residual after block l of this stage's n-th step into <prefix>.<n>.<l>.f32
        static const char* dump = getenv("FB_M5N_DUMP");
        static int nstep[NL] = {};
        if (dump && T > graph_max) {
            vector<float> h((size_t)T * DR);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h.data(), R, h.size() * 4, cudaMemcpyDeviceToHost));
            if (FILE* f = fopen((string(dump) + "." + to_string(nstep[l]++) + "." + to_string(l) + ".f32").c_str(), "wb")) {
                fwrite(h.data(), 4, h.size(), f);
                fclose(f);
            }
        }
    }

    void head(int nlog, cudaStream_t st) {
        if (is_q8_act(out)) {
            m5n_read_rows_q8(R, md->lrow, fp(out_read), fp(out_norm), eps, nullptr, act.q, act.s, nlog, st);
            gemm_preq(out, logits, nlog);
        } else {
            op_gather_rows(R, DR, nlog, Rg, md, st);
            m5n_read(Rg, fp(out_read), fp(out_norm), eps, xh, nlog, st);
            gemm(out, xh, logits, nlog, st);
        }
    }

    void head_cand(int nlog, cudaStream_t st) {
        head(nlog, st);
        op_sample_cand(logits, nlog, NV, CAND_K, chist, csel, CCAP, cval, cidx, ccnt, st);
    }

    // ---- the MTP layer (last stage): the step's mtp_rows rows (mm: their slots and positions, mrow: their rows of R, me: the
    // embeddings of the tokens after them) through its input projection into its KV cache; then the block and the lm head's
    // argmax on the mtp_drafts draft rows (mm->lrow, at mq's positions). With the chain (mtp_levels) each further level runs
    // the block on the previous one's normed output and its drafts' embeddings, one position on (mq + level), into dids +
    // level * LMAX (the draft head's probability in dprob)
    void mtp_layer(cudaStream_t st) {
        const int T = mtp_rows, nf = mtp_drafts, nl = mtp_levels;
        m5n_read_rows(R, mrow, fp(out_read), fp(out_norm), eps, y, T, st);   // the target's hidden: the head's read of the row
        mtp_input(me, y, mx, T, mm, st);
        if (!nf)
            return;   // a prompt-only step just fills the MTP cache

        op_gather_rows(mx, D, nf, mh, mm, st);
        mtp_block(mh, nf, mq, dids, nullptr, st);
        for (int lv = 1; lv < nl; lv++) {
            m5n_embed_q8(embq, dids + (lv - 1) * LMAX, nf, me, st);
            mtp_input(me, mo, mh, nf, mq + lv, st);
            mtp_block(mh, nf, mq + lv, dids + lv * LMAX, dprob + lv * LMAX, st);
        }
    }

    // the block's input of T rows, xo = W_eh [RMSNorm(e; enorm) | RMSNorm(h; hnorm)] (embedding first), and its attention's
    // K, V and index keys at m's positions
    void mtp_input(const float* e, const float* h, float* xo, int T, const Meta* m, cudaStream_t st) {
        const Layer& lw = mtp.b;
        op_rms(e, D, hg, 2 * D, fp(mtp.enorm), 1, T, D, eps, st);
        op_rms(h, D, hg + D, 2 * D, fp(mtp.hnorm), 1, T, D, eps, st);
        gemm(mtp.eh, hg, xo, T, st);
        op_rms(xo, D, x, D, fp(lw.attn_norm), 1, T, D, eps, st);
        if (T <= 8 && is_q8_act(lw.k) && lw.k.type == lw.v.type && lw.k.type == lw.ik.type) {
            cu_quant(lw.k.type, x, T, lw.k.K, act);
            cu_gemv_multi(lw.k.type, { { lw.k.p, lw.v.p, lw.ik.p, nullptr }, { kk, vv, ikb, nullptr }, { lw.k.N, lw.v.N, lw.ik.N, 0 } },
                          lw.k.ld, act, T, lw.k.K);
        } else {
            gemm(lw.k, x, kk, T, st);
            gemm(lw.v, x, vv, T, st, &lw.k);
            gemm(lw.ik, x, ikb, T, st, &lw.v);
        }
        m5n_layernorm(ikb, fp(lw.ikn_w), fp(lw.ikn_b), ikb, T, ID, leps, st);
        m5n_kv_put(kk, vv, ikb, Km, kvt, T, m, st);
    }

    static int mtp_vocab() {
        static const int v = [] {
            const char* s = getenv("FB_M5N_MTP_VOCAB");
            int n = s ? atoi(s) : 131072;   // top 131K BPE prefix: 96.4% coverage, 0 extra VRAM, 2x faster MTP draft head (100% verified by full 262K head)
            if (n <= 0 || n > NV)
                n = NV;
            return (n + 127) & ~127;
        }();
        return v;
    }

    // the block over nf rows of input xi at m's positions (their K and V in the cache): attention as attention()'s, the latent
    // MoE of the shortcut RMSNorm(xi; short) with every expert resident (slot e: expert e) and the shared expert of
    // RMSNorm(xi + a; ffn), the output RMSNorm(xi + a + moe; norm) into mo, the lm head's argmax into did (its probability
    // into prob, if given)
    void mtp_block(const float* xi, int nf, const Meta* m, int* did, float* prob, cudaStream_t st) {
        const Layer& lw = mtp.b;
        op_rms(xi, D, x, D, fp(lw.attn_norm), 1, nf, D, eps, st);
        gemm(lw.q, x, q, nf, st);
        if (is_q8_act(lw.iq)) {
            m5n_layernorm_q8(x, fp(lw.iqn_w), fp(lw.iqn_b), act.q, act.s, nf, D, leps, st);
            gemm_preq(lw.iq, iq, nf);
        } else {
            m5n_layernorm(x, fp(lw.iqn_w), fp(lw.iqn_b), xn, nf, D, leps, st);
            gemm(lw.iq, xn, iq, nf, st);
        }
        if (nf <= 8)
            m5n_gemvf2(lw.iw, IH, iwt, nullptr, 0, nullptr, x, nf, D, st);
        else
            op_gemvf(lw.iw, 0, x, iwt, nf, IH, D, st, 1024);
        for (int t0 = 0; t0 < nf; t0 += QC) {
            const int nq = std::min(QC, nf - t0);
            m5n_idx_score(iq, iwt, Km, kvt, isc, CTX, t0, nq, m, st);
            m5n_idx_top(isc, CTX, sel, t0, nq, m, st);
        }
        m5n_attn(q, Km, sel, kvt, o, part, nf, m, st);
        gemm(lw.wo, o, y, nf, st);
        op_add(y, xi, (size_t)nf * D, st);   // the residual after the attention
        op_rms(xi, D, xs, D, fp(lw.short_norm), 1, nf, D, eps, st);

        if (nf <= 8 && lw.router.type == fb::T_F32)
            m5n_gemvf2(fp(lw.router), lw.router.N, lg, nullptr, 0, nullptr, xs, nf, lw.router.K, st);
        else
            gemm(lw.router, xs, lg, nf, st);
        m5n_route(lg, fp(lw.bias), rscale, nf, ids, wts, dslot_all, ng, gslot, goff, rows, pos, nmiss, st);
        gemm(lw.ldown, xs, zl, nf, st);
        op_rms(y, D, xf, D, fp(lw.ffn_norm), 1, nf, D, eps, st);
        gemm(lw.sh_up, xf, hg, nf, st);
        if (is_q8_act(lw.sh_down)) {
            m5n_relu2_q8(hg, act.q, act.s, (size_t)nf * FF, clamp, st);
            gemm_preq(lw.sh_down, ys, nf);
        } else {
            m5n_relu2(hg, hg, (size_t)nf * FF, clamp, st);
            gemm(lw.sh_down, hg, ys, nf, st);
        }
        const int A = nf * TOPK, gmax = std::min(A, NE);
        const Wt &eu = mtp.up, &ed = mtp.down;
        cu_quant(eu.type, zl, nf, DL, act);
        cu_gemv_grouped(eu.type, eu.p, eu.ld, eu.ld * FF, ng, gslot, goff, rows, gmax, act, gu, FF, DL);
        if (cu_act(ed.type) == (32 << 8)) {
            m5n_relu2_moe_q8(gu, act.q, act.s, ng, goff, A, FF, clamp, st);
        } else {
            m5n_relu2(gu, hh, (size_t)A * FF, clamp, st);
            cu_quant(ed.type, hh, A, FF, act);
        }
        cu_gemv_grouped(ed.type, ed.p, ed.ld, ed.ld * DL, ng, gslot, goff, nullptr, gmax, act, yd, DL, FF);
        m5n_moe_gather(yd, pos, wts, yg, nf, st);
        if (is_q8_act(lw.lup)) {
            m5n_latent_norm_q8(yg, nullptr, nmiss, fp(lw.lnorm), eps, act.q, act.s, nf, st);
            gemm_preq(lw.lup, yl, nf);
        } else {
            m5n_latent_norm(yg, nullptr, nmiss, fp(lw.lnorm), eps, rn, nf, st);
            gemm(lw.lup, rn, yl, nf, st);
        }
        op_add(yl, ys, (size_t)nf * D, st);
        op_add(yl, y, (size_t)nf * D, st);
        op_rms(yl, D, mo, D, fp(mtp.norm), 1, nf, D, eps, st);
        Wt out_m = out;
        out_m.N = mtp_vocab();
        gemm(out_m, mo, logits, nf, st);
        op_argmax_rows(logits, nf, out_m.N, nullptr, did, st, prob, amx);
    }

    // ---- split MTP path when MTP's 512 experts live in DRAM (mtp.exp_cpu):
    // mtp_pre runs input + shortcut router/ldown + host copies -> parallel (mtp_attn_sh on GPU, mtp_cpu_exps on CPU) -> mtp_post
    void mtp_pre(int lv, cudaStream_t st) {
        const Layer& lw = mtp.b;
        const int nf = mtp_drafts;
        if (lv == 0) {
            const int T = mtp_rows;
            m5n_read_rows(R, mrow, fp(out_read), fp(out_norm), eps, y, T, st);
            mtp_input(me, y, mx, T, mm, st);
            if (!nf)
                return;
            op_gather_rows(mx, D, nf, mh, mm, st);
        } else {
            m5n_embed_q8(embq, dids + (lv - 1) * LMAX, nf, me, st);
            mtp_input(me, mo, mh, nf, mq + lv, st);
        }
        op_rms(mh, D, xs, D, fp(lw.short_norm), 1, nf, D, eps, st);
        if (nf <= 8 && lw.router.type == fb::T_F32)
            m5n_gemvf2(fp(lw.router), lw.router.N, lg, nullptr, 0, nullptr, xs, nf, lw.router.K, st);
        else
            gemm(lw.router, xs, lg, nf, st);
        m5n_route(lg, fp(lw.bias), rscale, nf, ids, wts, dslot_all, ng, gslot, goff, rows, pos, nmiss, st);
        gemm(lw.ldown, xs, zl, nf, st);
        const int A = nf * TOPK;
        op_copies({ { hmtp_ids, hmtp_wts, hmtp_zl, nullptr }, { ids, wts, zl, nullptr }, { A, A, nf * DL, 0 } }, st);
    }

    void mtp_attn_sh(int lv, cudaStream_t st) {
        const Layer& lw = mtp.b;
        const int nf = mtp_drafts;
        const Meta* m = mq + lv;
        op_rms(mh, D, x, D, fp(lw.attn_norm), 1, nf, D, eps, st);
        gemm(lw.q, x, q, nf, st);
        if (is_q8_act(lw.iq)) {
            m5n_layernorm_q8(x, fp(lw.iqn_w), fp(lw.iqn_b), act.q, act.s, nf, D, leps, st);
            gemm_preq(lw.iq, iq, nf);
        } else {
            m5n_layernorm(x, fp(lw.iqn_w), fp(lw.iqn_b), xn, nf, D, leps, st);
            gemm(lw.iq, xn, iq, nf, st);
        }
        if (nf <= 8)
            m5n_gemvf2(lw.iw, IH, iwt, nullptr, 0, nullptr, x, nf, D, st);
        else
            op_gemvf(lw.iw, 0, x, iwt, nf, IH, D, st, 1024);
        for (int t0 = 0; t0 < nf; t0 += QC) {
            const int nq = std::min(QC, nf - t0);
            m5n_idx_score(iq, iwt, Km, kvt, isc, CTX, t0, nq, m, st);
            m5n_idx_top(isc, CTX, sel, t0, nq, m, st);
        }
        m5n_attn(q, Km, sel, kvt, o, part, nf, m, st);
        gemm(lw.wo, o, y, nf, st);
        op_add(y, mh, (size_t)nf * D, st);
        op_rms(y, D, xf, D, fp(lw.ffn_norm), 1, nf, D, eps, st);
        gemm(lw.sh_up, xf, hg, nf, st);
        if (is_q8_act(lw.sh_down)) {
            m5n_relu2_q8(hg, act.q, act.s, (size_t)nf * FF, clamp, st);
            gemm_preq(lw.sh_down, ys, nf);
        } else {
            m5n_relu2(hg, hg, (size_t)nf * FF, clamp, st);
            gemm(lw.sh_down, hg, ys, nf, st);
        }
    }

    void mtp_post(int lv, cudaStream_t st) {
        const Layer& lw = mtp.b;
        const int nf = mtp_drafts;
        int* did = dids + lv * LMAX;
        float* prob = lv == 0 ? nullptr : dprob + lv * LMAX;
        if (is_q8_act(lw.lup)) {
            m5n_latent_norm_q8(nullptr, hmtp_yr, nmiss, fp(lw.lnorm), eps, act.q, act.s, nf, st);
            gemm_preq(lw.lup, yl, nf);
        } else {
            m5n_latent_norm(nullptr, hmtp_yr, nmiss, fp(lw.lnorm), eps, rn, nf, st);
            gemm(lw.lup, rn, yl, nf, st);
        }
        op_add(yl, ys, (size_t)nf * D, st);
        op_add(yl, y, (size_t)nf * D, st);
        op_rms(yl, D, mo, D, fp(mtp.norm), 1, nf, D, eps, st);
        Wt out_m = out;
        out_m.N = mtp_vocab();
        gemm(out_m, mo, logits, nf, st);
        op_argmax_rows(logits, nf, out_m.N, nullptr, did, st, prob, amx);
    }

    void mtp_cpu_prep(int nf) {
        const int at_e = cpug::act_type(mtp.exp_tg, DL);
        const size_t lde = cpug::row_bytes(at_e, DL);
        uint8_t* aq = (uint8_t*)(((uintptr_t)mtp_axe.data() + 63) & ~uintptr_t(63));
        for (int r = 0; r < nf; r++)
            qfn::quant_act(at_e, hmtp_zl + (size_t)r * DL, aq + (size_t)r * lde, DL);
    }

    void mtp_cpu_item(int item) {
        const int r = item / TOPK, e = hmtp_ids[item];
        const int at_e = cpug::act_type(mtp.exp_tg, DL), at_h = cpug::act_type(mtp.exp_td, FF);
        const size_t lde = cpug::row_bytes(at_e, DL), ldh = cpug::row_bytes(at_h, FF);
        const uint8_t* aq = (const uint8_t*)(((uintptr_t)mtp_axe.data() + 63) & ~uintptr_t(63)) + (size_t)r * lde;
        const uint8_t* wu = mtp.up_ptr + (size_t)e * FF * mtp.exp_ldg;
        const uint8_t* wd = mtp.dn_ptr + (size_t)e * DL * mtp.exp_ldd;
        thread_local vector<float> up(FF), h(FF);
        thread_local vector<uint8_t> ah(ldh + 64);
        uint8_t* ahp = (uint8_t*)(((uintptr_t)ah.data() + 63) & ~uintptr_t(63));
        cpug::run(mtp.exp_tg, wu, mtp.exp_ldg, aq, lde, 1, DL, up.data(), FF);
        g_glue.relu2_tanh(up.data(), h.data(), FF, clamp);
        qfn::quant_act(at_h, h.data(), ahp, FF);
        cpug::run(mtp.exp_td, wd, mtp.exp_ldd, ahp, ldh, 1, FF, mtp_out_tmp.data() + (size_t)item * DL, DL);
    }

    void mtp_cpu_sum(int nf) {
        for (int r = 0; r < nf; r++) {
            float* dst = hmtp_yr + (size_t)r * DL;
            memset(dst, 0, DL * 4);
            for (int k = 0; k < TOPK; k++) {
                const float wt = hmtp_wts[r * TOPK + k];
                const float* src = mtp_out_tmp.data() + (size_t)(r * TOPK + k) * DL;
                for (int d = 0; d < DL; d++)
                    dst[d] += wt * src[d];
            }
        }
    }

    // the MTP pass's rows (a CPU job after sampling): every row of the step whose next token is known now (a rejected
    // draft's row is not), with that token's embedding; a draft row at the last of each sampled segment, at its position p;
    // with the chain (when some sampled segment may verify it) level lv at p + lv where the sequence's pages and the context
    // reach it, else at position 0 of the trash page (its draft unused)
    void mtp_meta(vector<Seg>& sg) {
        const Tensor& te = tc.model.get("token_embd.weight");
        Meta& Mm = *hmm;
        meta_init(Mm);
        mtp_levels = std::any_of(sg.begin(), sg.end(), [](const Seg& g) { return g.sample && g.chain_ok; }) ? depth : 1;
        for (int lv = 0; lv < mtp_levels; lv++)
            meta_init(hmq[lv]);
        int n = 0, nf = 0, r = 0, i = 0;   // rows, draft rows, the segment's first row of the step, the segment
        auto row = [&](const Seg& g, int k, int next) {
            hmrow[n] = r + k;
            Mm.pos[n] = g.p0 + k;
            Mm.slot[n] = g.sq->slot;
            Mm.tseg[n] = i;
            deq(te.type, te.row(next), D, hme + (size_t)n * D);
            n++;
        };

        for (Seg& g : sg) {
            const int len = (int)g.tok.size();
            Mm.s0[i] = n;
            Mm.sslot[i] = g.sq->slot;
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
                const int p = Mm.pos[n - 1], room = (int)g.sq->pages.size() * KP;
                g.mchain = 0;
                for (int lv = 0; lv < mtp_levels; lv++) {
                    Meta& C = hmq[lv];
                    const bool ok = !lv || (g.chain_ok && p + lv < room && p + lv < CTX && g.mchain == lv - 1);
                    g.mchain += lv && ok;
                    C.pos[nf] = ok ? p + lv : 0;
                    C.slot[nf] = C.sslot[nf] = g.sq->slot;
                    C.tseg[nf] = C.s0[nf] = C.lrow[nf] = nf;
                    C.sn[nf] = 1;
                    C.poff[nf] = C.npages;
                    if (ok) {
                        std::copy(g.sq->pages.begin(), g.sq->pages.end(), C.page + C.npages);
                        C.npages += (int)g.sq->pages.size();
                    } else {
                        C.page[C.npages++] = trash;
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
        for (int lv = 0; lv < mtp_levels; lv++) {
            Meta& C = hmq[lv];
            C.T = C.nlog = C.nseg = nf;
            C.n2 = C.nc = 0;
        }

        mtp_rows = n;
        mtp_drafts = nf;
    }

    // n rows of the residual r as the head's read has them before its norm, sum_s sigmoid(r_s) S_s, into x: Residual view's
    // rows (the dense models': their last layer's before the norm)
    void mix(const float* r, float* x, int n) const {
        for (int t = 0; t < n; t++)
            for (int i = 0; i < D; i++) {
                const float* s = r + (size_t)t * DR + i;
                x[(size_t)t * D + i] = mixc[0] * s[0] + mixc[1] * s[D] + mixc[2] * s[2 * D];
            }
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

    // as qfn::Model::sample, over this vocabulary; without top-k only the logits above min-p's floor (less a margin, the cut
    // below stays exact) are sorted, not the 262144 (its default: 30 ms a token)
    static int sample(const float* lo, const Sampling& sp, std::mt19937& rng) {
        if (sp.temp <= 0)
            return g_glue.argmax(lo, NV);

        int k = sp.top_k > 0 ? std::min(sp.top_k, NV) : NV;
        auto better = [&](int i, int j) { return lo[i] > lo[j] || (lo[i] == lo[j] && i < j); };
        thread_local vector<int> idx(NV);
        if (k <= 256) {
            k = g_glue.topk(lo, NV, k, idx.data());
        } else {
            const float floor = sp.min_p > 0 ? g_glue.max(lo, NV) + sp.temp * logf(sp.min_p) - 0.01f : -INFINITY;
            const int c = g_glue.above(lo, NV, floor, idx.data(), NV);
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

    // the step's token rows t0 .. t1 - 1 into hR (every stream)
    void embed(const int* tok, const float* const* img, int t0, int t1) {
        const Tensor& t = tc.model.get("token_embd.weight");
        for (int i = t0; i < t1; i++) {
            float* r = hR + (size_t)i * DR;
            if (img[i])
                memcpy(r, img[i], D * 4);
            else
                deq(t.type, t.row(tok[i]), D, r);
            for (int c = 1; c < NR; c++)
                memcpy(r + c * D, r, D * 4);
        }
    }

    // the CPU experts, as glm::Model's, in the latent: rows of DL in and out, FF hidden
    using Scratch = qfn::Model::Scratch;

    struct Moe {
        vector<vector<pair<int, float>>> rows;
        vector<int> used, u0, ord;
        vector<float*> xe, h, out;
        vector<uint8_t*> axe, ah;
        vector<size_t> lda_e, lda_h;
        bool q_split = false;
        unique_ptr<std::once_flag[]> qonce;
        Scratch buf;
        int C = 1;
        vector<fio::BlobLru::Blob> w;
        vector<vector<int>> reads;   // per CPU domain: the experts its DRAM cache misses
        vector<vector<int>> hits;    // and those it holds
        vector<Job*> after;          // a missed expert's up rows, released by its read
        std::once_flag once;
        vector<Job*> down;
        atomic<int> columns[RC]{};
    };

    const uint8_t* bundle(Moe& mo, int l, int ui) {
        if (xc->full)
            return xc->preloaded(l, mo.used[ui]);
        return mo.w[ui]->data();
    }

    // block l's routing of T tokens (from the GPU): the misses' rows by expert; when slist != null, split heavy misses
    // to GPU streaming (slist, with row counts in srows) and light misses to CPU so both finish together
    void routing(Moe& mo, int l, int T, int workers, bool tail, vector<int>* slist = nullptr, vector<int>* srows = nullptr) {
        const size_t roff = super_active ? 0 : l * a2();
        const int* rid = hids + roff;
        const int* rpos = hpos + roff;
        const float* rwts = hwts + roff;
        mo.rows.resize(NE);
        int hit = 0;
        for (int i = 0; i < T * TOPK; i++) {
            xc->cnt[l * NE + rid[i]].fetch_add(1, std::memory_order_relaxed);
            if (rpos[i] < 0)
                mo.rows[rid[i]].push_back({ i / TOPK, rwts[i] });
            else
                hit++;
        }

        xc->n_hit += hit;
        xc->n_all += T * TOPK;
        xc->recent(l, rid, T * TOPK, T);
        if (tail && xc->skip_tail(mo.rows, rid, rpos, rwts, T, TOPK))
            memset(hyr, 0, (size_t)T * DL * 4);

        if (slist && srows) {
            // Sort all missed experts ascending by row count: CPU takes the lightest (lowest FLOPs/MB), GPU streams the rest
            vector<int> all_miss;
            for (int e = 0; e < NE; e++)
                if (!mo.rows[e].empty())
                    all_miss.push_back(e);
            std::stable_sort(all_miss.begin(), all_miss.end(), [&](int a, int b) { return mo.rows[a].size() < mo.rows[b].size(); });
            // Default: time-balanced split for zero-copy streaming. FB_M5N_STREAM_CPU=0 streams 100% to GPU.
            static const int cpu_share = [] {
                const char* v = getenv("FB_M5N_STREAM_CPU");
                return v ? atoi(v) : 100;
            }();
            const double pcie_ms_per_exp = (double)xc->L[l].bytes / (23.0e6);   // ~0.146 ms/expert at ~23 GB/s real PCIe Gen4
            const double cpu_ms_per_row = (T >= 4096 ? 0.019 : 0.025) * (12.0 / std::max(workers, 1));
            const double cpu_base_per_exp = (T >= 4096 ? 0.022 : 0.032) * (12.0 / std::max(workers, 1));
            double cpu_est = 0;
            size_t split = 0;
            if (cpu_share > 0) {
                for (; split < all_miss.size(); split++) {
                    const int r = (int)mo.rows[all_miss[split]].size();
                    const double next_cpu = cpu_est + cpu_base_per_exp + r * cpu_ms_per_row;
                    const double rem_gpu = (double)(all_miss.size() - split - 1) * pcie_ms_per_exp;
                    if (next_cpu > rem_gpu * (cpu_share / 100.0))
                        break;
                    cpu_est = next_cpu;
                }
            }
            for (size_t i = split; i < all_miss.size(); i++) {
                const int e = all_miss[i];
                slist->push_back(e);
                srows->push_back((int)mo.rows[e].size());
                mo.rows[e].clear();
            }
        }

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

        // few misses: each expert's rows in chunks over the workers, up to 12 (whole panels of 64 columns each)
        mo.C = std::clamp(workers / std::max(n, 1), 1, DL / 64);

        mo.xe.resize(n);
        mo.h.resize(n);
        mo.out.resize(n);
        mo.w.resize(n);
        const int tg = xc->L[l].tg, td = xc->L[l].td;
        const int at_e = cpug::act_type(tg, DL), at_h = cpug::act_type(td, FF);
        const size_t lde = cpug::row_bytes(at_e, DL), ldh = cpug::row_bytes(at_h, FF);
        mo.q_split = at_h == fb::T_Q8_0;
        if (mo.C > 1) {
            mo.axe.resize(n);
            mo.ah.resize(n);
            mo.lda_e.resize(n);
            mo.lda_h.resize(n);
            if (!mo.q_split)
                mo.qonce.reset(new std::once_flag[n]());
        }
        size_t Rn = 0, qbytes = 0;
        for (int e : mo.used) {
            const size_t m = mo.rows[e].size();
            Rn += m;
            if (mo.C > 1)
                qbytes += ((m * lde + 63) & ~size_t(63)) + ((m * ldh + 63) & ~size_t(63));
        }
        float* f = Rn ? mo.buf.get(Rn * (2 * DL + FF) + (qbytes + 63 + 3) / 4) : nullptr;
        uint8_t* qp = f ? (uint8_t*)(((uintptr_t)(f + Rn * (2 * DL + FF)) + 63) & ~uintptr_t(63)) : nullptr;
        const float* src_xf = hxf_at(l, T);
        for (int ui = 0; ui < n; ui++) {
            const auto& r = mo.rows[mo.used[ui]];
            mo.xe[ui] = f;
            mo.h[ui] = f += r.size() * DL;
            mo.out[ui] = f += r.size() * FF;
            f += r.size() * DL;
            for (size_t i = 0; i < r.size(); i++)
                memcpy(mo.xe[ui] + i * DL, src_xf + (size_t)r[i].first * DL, DL * 4);
            if (mo.C > 1) {
                mo.lda_e[ui] = lde;
                mo.lda_h[ui] = ldh;
                mo.axe[ui] = qp;
                qp += (r.size() * lde + 63) & ~size_t(63);
                mo.ah[ui] = qp;
                qp += (r.size() * ldh + 63) & ~size_t(63);
                for (size_t i = 0; i < r.size(); i++)
                    qfn::quant_act(at_e, mo.xe[ui] + i * DL, mo.axe[ui] + i * lde, DL);
            }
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

    void expert_gu(int l, Moe& mo, int item) {   // the up rows and relu2 (no gate)
        const auto& xl = xc->L[l];
        const int ui = item / mo.C;
        const int r0 = span(FF, mo.C, item % mo.C), n = span(FF, mo.C, item % mo.C + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(mo, l, ui);
        thread_local vector<float> up;
        up.resize((size_t)M * n);
        if (mo.C == 1)
            cpu_gemm(xl.tg, b + r0 * xl.ldg, xl.ldg, mo.xe[ui], M, DL, up.data(), n);
        else
            cpug::run(xl.tg, b + r0 * xl.ldg, xl.ldg, mo.axe[ui], mo.lda_e[ui], M, DL, up.data(), n);
        for (int i = 0; i < M; i++) {
            float* h = mo.h[ui] + (size_t)i * FF + r0;
            g_glue.relu2_tanh(up.data() + (size_t)i * n, h, n, clamp);
            if (mo.C > 1 && mo.q_split)
                qfn::quant_act(fb::T_Q8_0, h, mo.ah[ui] + (size_t)i * mo.lda_h[ui] + cpug::row_bytes(fb::T_Q8_0, r0), n);
        }
    }

    void expert_down(int l, Moe& mo, int item) {
        const auto& xl = xc->L[l];
        const int ui = item / mo.C;
        const int r0 = span(DL, mo.C, item % mo.C), n = span(DL, mo.C, item % mo.C + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(mo, l, ui);
        if (mo.C == 1) {
            cpu_gemm(xl.td, b + FF * xl.ldg, xl.ldd, mo.h[ui], M, FF, mo.out[ui], DL);
            return;
        }
        if (!mo.q_split)
            std::call_once(mo.qonce[ui], [&] {
                const int at_h = cpug::act_type(xl.td, FF);
                for (int i = 0; i < M; i++)
                    qfn::quant_act(at_h, mo.h[ui] + (size_t)i * FF, mo.ah[ui] + (size_t)i * mo.lda_h[ui], FF);
            });
        if (M == 1) {
            cpug::run(xl.td, b + FF * xl.ldg + r0 * xl.ldd, xl.ldd, mo.ah[ui], mo.lda_h[ui], 1, FF, mo.out[ui] + r0, n);
            return;
        }
        thread_local vector<float> o;
        o.resize((size_t)M * n);
        cpug::run(xl.td, b + FF * xl.ldg + r0 * xl.ldd, xl.ldd, mo.ah[ui], mo.lda_h[ui], M, FF, o.data(), n);
        for (int i = 0; i < M; i++)
            memcpy(mo.out[ui] + (size_t)i * DL + r0, o.data() + (size_t)i * n, n * 4);
    }

    void reduce(Moe& mo, int T, int item) {
        const int c0 = item * (DL / RC), n = DL / RC;
        auto row = [&](int t) { return hyr + (size_t)t * DL + c0; };
        for (int t = 0; t < T; t++)
            memset(row(t), 0, n * 4);
        for (int k : mo.ord) {
            auto& r = mo.rows[mo.used[k]];
            for (size_t i = 0; i < r.size(); i++)
                g_glue.axpy(row(r[i].first), mo.out[k] + i * DL + c0, r[i].second, n);
        }
    }

    void reduce_ready(Moe& mo, int T, int item) {
        const int c0 = span(DL, mo.C, item % mo.C), c1 = span(DL, mo.C, item % mo.C + 1);
        for (int c = c0 / (DL / RC); c <= (c1 - 1) / (DL / RC); c++)
            if (mo.columns[c].fetch_sub(1) == 1)
                reduce(mo, T, c);
    }

    // ---- snapshots (rt/kvstore.h), in block order so they restore under any split: a slot's GDP states and conv tails
    // (its current buffer); a page's rows of each attention block, whole, then the MTP layer's

    template <class Stages> static size_t snap_state(Stages& st0, int slot, int sbuf, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t sb = st0[0]->sbytes(), lS = GS * sb, lC = (size_t)3 * GC * 4;
        const size_t oC = NGDP * lS;
        for (auto* m : st0) {
            if (!ps)
                continue;
            const int dev = m->g->device, k0 = gdp_before(m->l0);
            const size_t b = sbuf_first(slot, m->n2, m->nc(), m->nbuf) + sbuf % sbuf_count(slot, m->n2, m->nc(), m->nbuf);
            if (m->sS) {
                ps->push_back({ dev, (uint8_t*)m->S + b * m->sS * sb, m->sS * sb, h + k0 * lS });
                ps->push_back({ dev, (uint8_t*)(m->ctail + b * m->sC), m->sC * 4, h + oC + k0 * lC });
            }
        }

        return oC + NGDP * lC;
    }

    template <class Stages> static size_t snap_page(Stages& st0, int page, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t n = M5N_PAGE * kv_bytes(st0[0]->kvt);
        const bool mtp = st0.back()->has_mtp;   // the MTP layer's rows after the attention blocks'
        for (auto* m : st0)
            if (ps) {
                for (int i = 0; i < m->natt(); i++)
                    ps->push_back({ m->g->device, (uint8_t*)m->kvp + ((size_t)i * m->npage + page) * n, n,
                                    h + (attn_before(m->l0) + i) * n });
                if (m->has_mtp)
                    ps->push_back({ m->g->device, (uint8_t*)m->Km + (size_t)page * n, n, h + NATT * n });
            }
        return (NATT + mtp) * n;
    }
};

// one wave: the stages in block order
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

    // the CPU experts of block l, as glm::Pipe::cpu_experts (their output rows in the latent)
    Job* cpu_experts(Step* s, Model* m, const shared_ptr<Model::Moe>& mo, int l, int T, Job* ready, function<void()> route) {
        XCache* xc = m->xc;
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

        for (int d = 0; d < (int)xc->lane.size(); d++) {
            Job* gu = add_job(s, xc->lane[d], K_EXPERTS, l);
            gu->wait = 1;
            gu->deps.push_back(ready);
            gu->prep = [mo, d](Job& j) { j.items = (int)mo->hits[d].size() * mo->C; };
            gu->cpu = [mo, d, gate_up](Job&, int i) { gate_up(mo->hits[d][i / mo->C] * mo->C + i % mo->C); };
            edge(gu, sum);

            Job* rd = add_job(s, xc->io, K_LOAD, l);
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
                                         (int16_t)l, 0 });
                    }

                    if (mo->C == 1 || mo->used.empty())
                        return;

                    mo->down.resize(mo->used.size());
                    for (int c = 0; c < Model::RC; c++) {
                        const int first = Model::chunk_of(DL, mo->C, c * (DL / Model::RC));
                        const int lastc = Model::chunk_of(DL, mo->C, (c + 1) * (DL / Model::RC) - 1);
                        mo->columns[c] = (int)mo->used.size() * (lastc - first + 1);
                    }

                    for (int dom = 0; dom < (int)xc->lane.size(); dom++) {
                        for (int ui = mo->u0[dom]; ui < mo->u0[dom + 1]; ui++) {
                            Job* down = mo->down[ui] = add_job(s, xc->lane[dom], K_EXPERTS, l);
                            down->items = down->wait = mo->C;
                            down->cpu = [=](Job&, int i) {
                                m->expert_down(l, *mo, ui * mo->C + i);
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

        Job* done = add_job(s, m->cpu, K_COMBINE, l);
        done->prep = [mo](Job& j) {
            j.items = 0;
            mo->buf.release();
        };

        edge(sum, done);
        return sum;
    }

    // One step of this wave, as glm::Pipe::plan's; with mtp the MTP pass after sampling, as qfn::Pipe::plan's
    Step* plan_super(shared_ptr<vector<Seg>> segs, uint32_t id, bool mtp, shared_ptr<Chain> after, shared_ptr<Chain> sig) {
        heap::Scope scope(heap::Scheduler);
        auto* s = new Step;
        s->id = id;
        s->wave = wave;
        s->t0 = now_ns();

        Seg& g = (*segs)[0];
        Model* m = stages[0];
        const int T = (int)g.tok.size();
        const int p0 = (int)(g.sq->toks.size() + g.sq->ahead.size());
        g.p0 = p0;
        for (int k = 0; k < 3; k++) {
            const int p = p0 - 1 - k, nt = (int)g.sq->toks.size();
            g.prev[k] = p < 0 ? -1 : p < nt ? g.sq->toks[p] : g.sq->ahead[p - nt];
        }
        g.lrow0 = 0;
        const int nsample = g.sample ? 1 : 0;
        const int nlog = g.nlog;
        const bool fresh = g.fresh;
        s->tokens = T;
        s->prefill = T;
        s->result = nsample;

        auto tok = make_shared<vector<int>>(g.tok.begin(), g.tok.end());
        auto img = make_shared<vector<const float*>>();
        img->reserve(T);
        for (int k = 0; k < T; k++)
            img->push_back(g.sq->erow(p0 + k));

        // Build per-tile Meta structs (each tile <= SUP_TILE = 1024 tokens)
        const int NT = (T + Model::SUP_TILE - 1) / Model::SUP_TILE;
        auto tmetas = make_shared<vector<Meta>>(NT);
        for (int ti = 0; ti < NT; ti++) {
            const int t0 = ti * Model::SUP_TILE, tk = std::min(Model::SUP_TILE, T - t0);
            Meta& M = (*tmetas)[ti];
            meta_init(M);
            M.T = tk;
            M.nseg = 1;
            M.nlog = (ti == NT - 1 && nlog > 0) ? 1 : 0;
            M.n2 = m->n2;
            M.nc = m->nc();
            M.nb = m->nbuf;
            M.s0[0] = 0;
            M.sn[0] = tk;
            M.sslot[0] = g.sq->slot;
            M.sbuf[0] = g.sq->sbuf;
            M.ckpt[0] = -1;
            M.poff[0] = 0;
            std::copy(g.sq->pages.begin(), g.sq->pages.end(), M.page);
            M.npages = (int)g.sq->pages.size();
            for (int k = 0; k < tk; k++) {
                M.pos[k] = M.rp[k][0] = M.rp[k][1] = M.rp[k][2] = p0 + t0 + k;
                M.slot[k] = g.sq->slot;
                M.tseg[k] = 0;
            }
            if (M.nlog)
                M.lrow[0] = tk - 1;
        }
        // Keep m->hm pointing to tile 0's flags (nseg=1, ckpt[0]=-1) so fast_gdp triggers cleanly
        memcpy(m->hm, &(*tmetas)[0], meta_bytes((*tmetas)[0]));

        Job* gate = nullptr;
        auto chained = [&](Job* j, int i) {
            if (after)
                after->after(i, j);
            if (sig) {
                Job* t = add_job(s, m->cpu, K_ROUTE, i < NL ? i : -1);
                t->prep = [sig, i](Job& t) {
                    t.items = 0;
                    sig->signal(i);
                };
                edge(j, t);
            }
        };
        if (after) {
            gate = add_job(s, m->cpu, K_ROUTE, -1);
            gate->prep = [](Job& j) { j.items = 0; };
            after->after(NL + 1, gate);
        }
        if (sig)
            sig->signal(NL + 2);

        auto gpu = [&](Kind k, int l, function<void(cudaStream_t)> fn) {
            Job* j = add_job(s, m->g, k, l, 0);
            j->gpu = [fn](Job&, void* st) { fn((cudaStream_t)st); };
            return j;
        };

        // Enter super-batch mode (re-slices existing scratch_ptr, 0 extra VRAM), upload ALL NT tile Metas ONCE via pinned memory
        // (eliminates all per-tile pageable cudaMemcpyAsync stalls on gpu0.compute!), and reset fresh sequence state.
        Job* prev = gpu(K_LOAD, -1, [m, T, NT, tmetas, fresh, slot = g.sq->slot](cudaStream_t q) {
            m->enter_super(T);
            for (int ti = 0; ti < NT; ti++)
                memcpy(m->hmeta_sup + (size_t)ti * m->sup.md_stride, &(*tmetas)[ti], meta_bytes((*tmetas)[ti]));
            CK(cudaMemcpyAsync(m->sup.md_sup, m->hmeta_sup, (size_t)NT * m->sup.md_stride, cudaMemcpyHostToDevice, q));
            if (fresh)
                m->reset(slot, q);
        });

        // Embed in tiles of SUP_TILE using existing hR (0 extra pinned RAM), H2D straight into R_s + t0*DR
        for (int ti = 0; ti < NT; ti++) {
            const int t0 = ti * Model::SUP_TILE, tk = std::min(Model::SUP_TILE, T - t0);
            const int nr = (tk + Model::ER - 1) / Model::ER;
            Job* emb = add_job(s, m->xc->io, K_EMBED, -1);
            emb->items = nr;
            emb->cpu = [m, tok, img, t0, tk](Job&, int i) {
                const int a = i * Model::ER, b = std::min(tk, (i + 1) * Model::ER);
                m->embed(tok->data() + t0, img->data() + t0, a, b);
            };
            edge(prev, emb);
            Job* up = add_job(s, m->g, K_COPY, -1, 1);
            up->what = C_EMBED;
            up->aux = (uint32_t)((size_t)tk * DR * 4);
            up->gpu = [m, t0, tk](Job&, void* st) {
                CK(cudaMemcpyAsync(m->sup.R_s + (size_t)t0 * DR, m->hR, (size_t)tk * DR * 4, cudaMemcpyHostToDevice, (cudaStream_t)st));
            };
            edge(emb, up);
            prev = up;
        }

        const bool zc_on = [] {
            const char* v = getenv("FB_M5N_ZEROCOPY");
            return !v || atoi(v) != 0;
        }();
        int nw = 0;
        for (CpuLane* c : m->xc->lane)
            nw += c->workers;

        for (int l = 0; l < NL; l++) {
            if (!is_moe(l)) {
                Job* j = gpu(K_QSA, l, [m, l, T, NT, tmetas](cudaStream_t q) {
                    for (int ti = 0; ti < NT; ti++) {
                        const int t0 = ti * Model::SUP_TILE, tk = std::min(Model::SUP_TILE, T - t0);
                        m->bind_super_tile(t0, ti);
                        m->mixer(l, tk, q, (*tmetas)[ti].pos[tk - 1]);
                        if (is_dense(l)) {
                            m->route(l, tk, q, false);
                            m->combine(l, tk, q);
                        }
                    }
                });
                edge(prev, j);
                chained(j, l);
                prev = j;
                continue;
            }

            // MoE layer over all T tokens:
            // 1. Route + latent down across all NT tiles
            Job* rt = gpu(K_ROUTE, l, [m, l, T, NT](cudaStream_t q) {
                for (int ti = 0; ti < NT; ti++) {
                    const int t0 = ti * Model::SUP_TILE, tk = std::min(Model::SUP_TILE, T - t0);
                    m->bind_super_tile(t0);
                    m->route(l, tk, q, false);
                }
            });
            edge(prev, rt);

            // 2. Copy all T tokens' routing + latent zl_s to pinned host
            Job* to_cpu = add_job(s, m->g, K_COPY, l, 2);
            to_cpu->what = C_TO_CPU;
            to_cpu->aux = (uint32_t)((size_t)T * (3 * TOPK * 4 + DL * 4));
            to_cpu->gpu = [m, T](Job&, void* st) {
                auto q = (cudaStream_t)st;
                const size_t A = (size_t)T * TOPK;
                CK(cudaMemcpyAsync(m->hids_sup, m->sup.ids_s, A * 4, cudaMemcpyDeviceToHost, q));
                CK(cudaMemcpyAsync(m->hwts_sup, m->sup.wts_s, A * 4, cudaMemcpyDeviceToHost, q));
                CK(cudaMemcpyAsync(m->hpos_sup, m->sup.pos_s_all, A * 4, cudaMemcpyDeviceToHost, q));
                CK(cudaMemcpyAsync(m->hxf_sup, m->sup.zl_s, (size_t)T * DL * 4, cudaMemcpyDeviceToHost, q));
            };
            edge(rt, to_cpu);

            auto mo = make_shared<Model::Moe>();
            auto slist = make_shared<vector<int>>();
            auto srows = make_shared<vector<int>>();
            auto had_yg = make_shared<bool>(false);
            Job* cb = gpu(K_COMBINE, l, [m, mo, had_yg, l, T, NT](cudaStream_t q) {
                CK(cudaMemsetAsync(m->nmiss, mo->used.empty() ? 0 : 1, sizeof(int), q));
                const bool yg_ok = *had_yg;
                for (int ti = 0; ti < NT; ti++) {
                    const int t0 = ti * Model::SUP_TILE, tk = std::min(Model::SUP_TILE, T - t0);
                    m->bind_super_tile(t0);
                    m->combine_super(l, tk, t0, q, yg_ok);
                }
            });
            chained(cb, l);

            if ((int)m->xc->L[l].ex.size() == NE) {
                m->xc->n_hit += T * TOPK;
                m->xc->n_all += T * TOPK;
                *had_yg = true;
                Job* all_res = gpu(K_EXPERTS, l, [m, l, T, NT, tmetas](cudaStream_t q) {
                    cu_quant(m->xc->L[l].tg, m->sup.zl_s, T, DL, m->sup.act_zl, CU_GROUPED);
                    for (int ti = 0; ti < NT; ti++) {
                        const int t0 = ti * Model::SUP_TILE, tk = std::min(Model::SUP_TILE, T - t0);
                        m->bind_super_tile(t0, ti);
                        m->res_moe_super(l, tk, q);
                        m->mixer(l, tk, q, (*tmetas)[ti].pos[tk - 1]);
                        m->shared_only_super(l, tk, q);
                    }
                });
                edge(rt, all_res);
                edge(all_res, cb);
            } else {
                // 3. While to_cpu + count run (~2.5 ms), quantize zl_s ONCE into act_zl and run first PRE_TILES of mixer+shared!
                const int PRE_TILES = std::min(2, NT);
                Job* prep_gpu = gpu(K_QSA, l, [m, l, T, PRE_TILES, tmetas](cudaStream_t q) {
                    cu_quant(m->xc->L[l].tg, m->sup.zl_s, T, DL, m->sup.act_zl, CU_GROUPED);
                    for (int ti = 0; ti < PRE_TILES; ti++) {
                        const int t0 = ti * Model::SUP_TILE, tk = std::min(Model::SUP_TILE, T - t0);
                        m->bind_super_tile(t0, ti);
                        m->mixer(l, tk, q, (*tmetas)[ti].pos[tk - 1]);
                        m->shared_only_super(l, tk, q);
                    }
                });
                edge(rt, prep_gpu);

                Job* count = add_job(s, m->cpu, K_ROUTE, l);
                edge(to_cpu, count);
                edge(count, cb);

                Job* after_prep = add_job(s, m->cpu, K_ROUTE, l);
                after_prep->items = 0;
                edge(prep_gpu, after_prep);
                edge(count, after_prep);

                Job* cpu_sum = cpu_experts(s, m, mo, l, T, count, [] {});
                edge(cpu_sum, cb);

                count->cpu = [s, m, mo, slist, srows, had_yg, l, T, NT, PRE_TILES, tmetas, nw, after_prep, cb, count, zc_on](Job&, int) {
                    m->routing(*mo, l, T, nw, false, slist.get(), srows.get());
                    const int n = (int)slist->size();
                    const size_t before = s->jobs.size();

                    // Pack full-T_S resident expert batches (reads each resident expert ONCE instead of NT=16x!)
                    struct RBatch { int lo, hi, ab; };
                    vector<RBatch> rbatches;
                    const int nres = (int)m->xc->L[l].ex.size();
                    if (nres > 0) {
                        vector<int> rcnt(nres, 0);
                        const int* rid = m->hids_sup;
                        const auto& slot_map = m->xc->L[l].slot;
                        for (int i = 0; i < T * TOPK; i++) {
                            const int sl = slot_map[rid[i]];
                            if (sl >= 0)
                                rcnt[sl]++;
                        }
                        for (int sl = 0; sl < nres;) {
                            while (sl < nres && rcnt[sl] == 0)
                                sl++;
                            if (sl >= nres)
                                break;
                            int lo = sl, hi = sl, ab = 0;
                            while (hi < nres && (ab == 0 || ab + rcnt[hi] <= Model::SUP_STREAM_ROWS)) {
                                ab += rcnt[hi];
                                hi++;
                            }
                            if (ab > 0)
                                rbatches.push_back({ lo, hi, ab });
                            sl = hi;
                        }
                    }

                    auto make_mix_tile = [&](int ti) {
                        const int t0 = ti * Model::SUP_TILE, tk = std::min(Model::SUP_TILE, T - t0);
                        Job* mt = add_job(s, m->g, K_QSA, l, 0);
                        mt->gpu = [m, l, t0, tk, ti, tmetas](Job&, void* st) {
                            auto q = (cudaStream_t)st;
                            m->bind_super_tile(t0, ti);
                            m->mixer(l, tk, q, (*tmetas)[ti].pos[tk - 1]);
                            m->shared_only_super(l, tk, q);
                        };
                        return mt;
                    };

                    bool yg_inited = false;
                    auto make_res_batch = [&](const RBatch& rb) {
                        const bool accum = yg_inited;
                        yg_inited = true;
                        Job* rj = add_job(s, m->g, K_EXPERTS, l, 0);
                        rj->gpu = [m, l, T, lo = rb.lo, hi = rb.hi, ab = rb.ab, accum](Job&, void* st) {
                            m->res_moe_super_range(l, T, lo, hi, ab, accum, (cudaStream_t)st);
                        };
                        return rj;
                    };

                    if (!n) {
                        Job* pg = after_prep;
                        for (const RBatch& rb : rbatches) {
                            Job* rj = make_res_batch(rb);
                            edge(pg, rj);
                            pg = rj;
                        }
                        for (int ti = PRE_TILES; ti < NT; ti++) {
                            Job* mt = make_mix_tile(ti);
                            edge(pg, mt);
                            pg = mt;
                        }
                        *had_yg = yg_inited;
                        edge(pg, cb);
                        s->left += (int)(s->jobs.size() - before);
                        return;
                    }

                    // Pre-pack streaming batches of <= SUP_SB (16) experts with <= SUP_STREAM_ROWS active rows
                    struct Batch { int i0, cnt, ab; };
                    vector<Batch> batches;
                    for (int i0 = 0; i0 < n;) {
                        int cnt = 0, ab = 0;
                        while (i0 + cnt < n && cnt < Model::SUP_SB) {
                            const int nr = (*srows)[i0 + cnt];
                            if (cnt > 0 && ab + nr > Model::SUP_STREAM_ROWS)
                                break;
                            ab += nr;
                            cnt++;
                        }
                        batches.push_back({ i0, cnt, ab });
                        i0 += cnt;
                    }

                    const int nb = (int)batches.size();
                    const int nr = (int)rbatches.size();
                    const size_t xb = m->xc->L[l].bytes, pay = m->xc->L[l].payload();
                    const bool zc = zc_on && m->xc->full && m->xc->host_pinned[l];
                    const bool zc_direct = zc && nb <= Model::SUP_MAX_BATCHES;
                    if (!zc)
                        m->ensure_super_host(T, true);
                    if (zc_direct) {
                        for (int b = 0; b < nb; b++) {
                            int* xm = m->hxmap_sup_all + (size_t)b * NE;
                            std::fill(xm, xm + NE, -1);
                            const int i0 = batches[b].i0, cnt = batches[b].cnt;
                            for (int k = 0; k < cnt; k++)
                                xm[(*slist)[i0 + k]] = k;
                        }
                    }
                    vector<Job*> h2d_jobs(nb), comp_jobs(nb);
                    Job* prev_gpu = after_prep;
                    int next_rb = 0, next_tile = PRE_TILES;

                    // Run 1 resident batch immediately while h2d_jobs[0] (~1.4 ms) is in flight!
                    if (next_rb < nr) {
                        Job* rj = make_res_batch(rbatches[next_rb++]);
                        edge(prev_gpu, rj);
                        prev_gpu = rj;
                    }

                    for (int b = 0; b < nb; b++) {
                        const int i0 = batches[b].i0, cnt = batches[b].cnt, ab = batches[b].ab;
                        const int buf = b % Model::SUP_RING;

                        Job* stg = nullptr;
                        if (!zc_direct) {
                            stg = add_job(s, m->xc->io, K_LOAD, l);
                            stg->items = zc ? 0 : cnt;
                            stg->prep = [m, slist, i0, cnt, buf](Job&) {
                                std::fill(m->hxmap_sup[buf], m->hxmap_sup[buf] + NE, -1);
                                for (int k = 0; k < cnt; k++)
                                    m->hxmap_sup[buf][(*slist)[i0 + k]] = k;
                            };
                            if (!zc)
                                stg->cpu = [m, slist, l, i0, buf, xb, pay](Job&, int k) {
                                    const int e = (*slist)[i0 + k];
                                    uint8_t* dst = m->hxslab_sup[buf] + (size_t)k * xb;
                                    if (m->xc->full)
                                        memcpy(dst, m->xc->preloaded(l, e), pay);
                                    else {
                                        auto bl = m->xc->bundle(l, e, true, true);
                                        memcpy(dst, bl->data(), pay);
                                    }
                                };
                        }

                        Job* up = add_job(s, m->g, K_COPY, l, 1);
                        up->what = C_XIN;
                        up->aux = (uint32_t)((size_t)cnt * (zc ? pay : xb) + NE * 4);
                        const int* xmap_src = zc_direct ? (m->hxmap_sup_all + (size_t)b * NE) : m->hxmap_sup[buf];
                        up->gpu = [m, slist, l, i0, buf, cnt, xb, pay, zc, xmap_src](Job&, void* st) {
                            auto q = (cudaStream_t)st;
                            if (zc) {
                                for (int k = 0; k < cnt; k++)
                                    CK(cudaMemcpyAsync(m->sup.xslab_r[buf] + (size_t)k * xb, m->xc->preloaded(l, (*slist)[i0 + k]), pay,
                                                       cudaMemcpyHostToDevice, q));
                            } else {
                                CK(cudaMemcpyAsync(m->sup.xslab_r[buf], m->hxslab_sup[buf], (size_t)cnt * xb, cudaMemcpyHostToDevice, q));
                            }
                            CK(cudaMemcpyAsync(m->sup.xmap_r[buf], xmap_src, NE * 4, cudaMemcpyHostToDevice, q));
                        };

                        Job* cmp = add_job(s, m->g, K_EXPERTS, l, 0);
                        const bool accum = yg_inited;
                        yg_inited = true;
                        cmp->gpu = [m, l, T, buf, cnt, ab, accum](Job&, void* st) {
                            m->moe_stream_super(l, T, buf, cnt, ab, accum, (cudaStream_t)st);
                        };

                        if (stg) {
                            if (b < Model::SUP_RING)
                                edge(count, stg);
                            else
                                edge(h2d_jobs[b - Model::SUP_RING], stg);
                            edge(stg, up);
                        } else {
                            if (b == 0)
                                edge(count, up);
                        }
                        if (b >= 1)
                            edge(h2d_jobs[b - 1], up);
                        if (b >= Model::SUP_RING)
                            edge(comp_jobs[b - Model::SUP_RING], up);
                        edge(up, cmp);
                        edge(prev_gpu, cmp);
                        prev_gpu = cmp;

                        // Interleave remaining resident batches + mixer/shared tiles into GPU compute gaps while H2D runs non-stop!
                        while (next_rb < nr && (b + 1) * (nr - 1) >= (next_rb) * nb) {
                            Job* rj = make_res_batch(rbatches[next_rb++]);
                            edge(prev_gpu, rj);
                            prev_gpu = rj;
                        }
                        const int rem_tiles = NT - PRE_TILES;
                        while (next_tile < NT && (b + 1) * rem_tiles >= (next_tile - PRE_TILES + 1) * nb) {
                            Job* mt = make_mix_tile(next_tile++);
                            edge(prev_gpu, mt);
                            prev_gpu = mt;
                        }

                        h2d_jobs[b] = up;
                        comp_jobs[b] = cmp;
                    }
                    while (next_rb < nr) {
                        Job* rj = make_res_batch(rbatches[next_rb++]);
                        edge(prev_gpu, rj);
                        prev_gpu = rj;
                    }
                    while (next_tile < NT) {
                        Job* mt = make_mix_tile(next_tile++);
                        edge(prev_gpu, mt);
                        prev_gpu = mt;
                    }
                    *had_yg = yg_inited;
                    edge(prev_gpu, cb);
                    s->left += (int)(s->jobs.size() - before);
                };
                edge(prep_gpu, cb);
            }
            prev = cb;
        }

        // Head + sampling (only if nlog > 0, i.e., final prompt chunk)
        const bool cand = qfn::sample_cands && nsample > 0 && g.sq->plain(Model::CAND_K);
        if (nlog) {
            Job* hd = gpu(K_HEAD, -1, [m, T, cand, NT](cudaStream_t q) {
                const int t0 = (NT - 1) * Model::SUP_TILE;
                m->bind_super_tile(t0, NT - 1);
                if (cand) {
                    m->head_cand(1, q);
                    CK(cudaMemcpyAsync(m->hccnt, m->ccnt, 4, cudaMemcpyDeviceToHost, q));
                    CK(cudaMemcpyAsync(m->hcval, m->cval, (size_t)Model::CCAP * 4, cudaMemcpyDeviceToHost, q));
                    CK(cudaMemcpyAsync(m->hcidx, m->cidx, (size_t)Model::CCAP * 4, cudaMemcpyDeviceToHost, q));
                } else {
                    m->head(1, q);
                    CK(cudaMemcpyAsync(m->hlogits, m->logits, (size_t)NV * 4, cudaMemcpyDeviceToHost, q));
                }
            });
            edge(prev, hd);
            prev = hd;
        }

        if (nsample) {
            Job* smp = add_job(s, m->cpu, K_HEAD, -1);
            smp->cpu = [m, segs, cand](Job&, int) {
                Seg& gs = (*segs)[0];
                thread_local vector<float> row(NV);
                if (cand)
                    gs.out = m->sample_cand(0, gs.sq->smp, gs.sq->rng);
                else {
                    const float* lo = gs.sq->adjust(m->hlogits, row, gs.tok, (int)gs.tok.size(), 0, gs.out);
                    gs.out = Model::sample(lo, gs.sq->smp, gs.sq->rng);
                }
            };
            edge(prev, smp);
            if (gate)
                edge(gate, smp);
            prev = smp;
        } else if (gate) {
            edge(gate, prev);
        }

        // Tiled MTP KV cache fill (and 1 draft token if nsample)
        const bool run_mtp = m->has_mtp && mtp;
        if (run_mtp) {
            const Tensor& te = m->tc.model.get("token_embd.weight");
            for (int ti = 0; ti < NT; ti++) {
                const int t0 = ti * Model::SUP_TILE, tk = std::min(Model::SUP_TILE, T - t0);
                const bool last_t = (ti == NT - 1);
                Job* prep = add_job(s, m->cpu, K_MTP, -1);
                prep->cpu = [m, segs, &te, t0, tk, T, p0, last_t](Job&, int) {
                    Seg& gs = (*segs)[0];
                    Meta& Mm = *m->hmm;
                    meta_init(Mm);
                    Mm.n2 = m->n2; Mm.nc = m->nc(); Mm.nb = m->nbuf;
                    Mm.s0[0] = 0; Mm.sslot[0] = gs.sq->slot; Mm.poff[0] = 0;
                    std::copy(gs.sq->pages.begin(), gs.sq->pages.end(), Mm.page);
                    Mm.npages = (int)gs.sq->pages.size();
                    int n = 0;
                    for (int k = 0; k < tk; k++) {
                        const int idx = t0 + k;
                        const int next = idx + 1 < T ? gs.tok[idx + 1] : gs.sample ? gs.out : gs.follow;
                        if (next >= 0) {
                            m->hmrow[n] = k;
                            Mm.pos[n] = p0 + idx;
                            Mm.slot[n] = gs.sq->slot;
                            Mm.tseg[n] = 0;
                            deq(te.type, te.row(next), D, m->hme + (size_t)n * D);
                            n++;
                        }
                    }
                    Mm.sn[0] = Mm.T = n;
                    Mm.nseg = 1;
                    Mm.nlog = (last_t && gs.sample && n > 0) ? 1 : 0;
                    if (Mm.nlog) {
                        Mm.lrow[0] = n - 1;
                        Meta& C = m->hmq[0];
                        meta_init(C);
                        C.T = C.nlog = C.nseg = 1;
                        C.pos[0] = Mm.pos[n - 1];
                        C.slot[0] = C.sslot[0] = gs.sq->slot;
                        C.tseg[0] = C.s0[0] = C.lrow[0] = 0;
                        C.sn[0] = 1;
                        C.poff[0] = 0;
                        std::copy(gs.sq->pages.begin(), gs.sq->pages.end(), C.page);
                        C.npages = (int)gs.sq->pages.size();
                        gs.mfull = 0;
                        gs.mchain = 0;
                    }
                    m->mtp_rows = n;
                    m->mtp_drafts = Mm.nlog;
                    m->mtp_levels = 1;
                };
                edge(prev, prep);

                if (!last_t || !nsample || !m->mtp.exp_cpu) {
                    Job* run = gpu(K_MTP, -1, [m, t0, last_t](cudaStream_t q) {
                        if (!m->mtp_rows)
                            return;
                        m->bind_super_tile(t0);
                        CK(cudaMemcpyAsync(m->mm, m->hmm, meta_bytes(*m->hmm), cudaMemcpyHostToDevice, q));
                        CK(cudaMemcpyAsync(m->mrow, m->hmrow, (size_t)m->mtp_rows * 4, cudaMemcpyHostToDevice, q));
                        CK(cudaMemcpyAsync(m->me, m->hme, (size_t)m->mtp_rows * D * 4, cudaMemcpyHostToDevice, q));
                        if (m->mtp_drafts)
                            CK(cudaMemcpyAsync(m->mq, m->hmq, meta_bytes(m->hmq[0]), cudaMemcpyHostToDevice, q));
                        m->mtp_layer(q);
                        if (last_t && m->mtp_drafts)
                            CK(cudaMemcpyAsync(m->hdids, m->dids, 4, cudaMemcpyDeviceToHost, q));
                    });
                    edge(prep, run);
                    prev = run;
                } else {
                    Job* pre_m = gpu(K_MTP, -1, [m, t0](cudaStream_t q) {
                        if (!m->mtp_rows)
                            return;
                        m->bind_super_tile(t0);
                        CK(cudaMemcpyAsync(m->mm, m->hmm, meta_bytes(*m->hmm), cudaMemcpyHostToDevice, q));
                        CK(cudaMemcpyAsync(m->mrow, m->hmrow, (size_t)m->mtp_rows * 4, cudaMemcpyHostToDevice, q));
                        CK(cudaMemcpyAsync(m->me, m->hme, (size_t)m->mtp_rows * D * 4, cudaMemcpyHostToDevice, q));
                        if (m->mtp_drafts)
                            CK(cudaMemcpyAsync(m->mq, m->hmq, meta_bytes(m->hmq[0]), cudaMemcpyHostToDevice, q));
                        m->mtp_pre(0, q);
                    });
                    edge(prep, pre_m);
                    Job* mid_m = gpu(K_MTP, -1, [m](cudaStream_t q) {
                        if (m->mtp_rows && m->mtp_drafts)
                            m->mtp_attn_sh(0, q);
                    });
                    edge(pre_m, mid_m);
                    Job* cpu_m = add_job(s, m->cpu, K_MTP, -1);
                    cpu_m->prep = [m](Job& j) {
                        if (!m->mtp_rows || !m->mtp_drafts) { j.items = 0; return; }
                        m->mtp_cpu_prep(1);
                        j.items = TOPK;
                    };
                    cpu_m->cpu = [m](Job&, int i) { m->mtp_cpu_item(i); };
                    edge(pre_m, cpu_m);
                    Job* sum_m = add_job(s, m->cpu, K_MTP, -1);
                    sum_m->prep = [m](Job& j) { j.items = (m->mtp_rows && m->mtp_drafts) ? 1 : 0; };
                    sum_m->cpu = [m](Job&, int) { m->mtp_cpu_sum(1); };
                    edge(cpu_m, sum_m);
                    Job* post_m = gpu(K_MTP, -1, [m](cudaStream_t q) {
                        if (!m->mtp_rows || !m->mtp_drafts)
                            return;
                        m->mtp_post(0, q);
                        CK(cudaMemcpyAsync(m->hdids, m->dids, 4, cudaMemcpyDeviceToHost, q));
                    });
                    edge(mid_m, post_m);
                    edge(sum_m, post_m);
                    prev = post_m;
                }
            }
            if (nsample) {
                Job* to_segs = add_job(s, m->cpu, K_MTP, -1);
                to_segs->cpu = [m, segs](Job&, int) {
                    Seg& gs = (*segs)[0];
                    if (gs.mfull >= 0) {
                        gs.mdraft = m->hdids[0];
                        gs.mmore.clear();
                    }
                };
                edge(prev, to_segs);
                prev = to_segs;
            }
            chained(prev, NL);
        } else if (sig) {
            sig->signal(NL);
        }

        // Restore normal wave pointers before this Step completes!
        Job* done = add_job(s, m->cpu, K_PLAN, -1);
        done->cpu = [m](Job&, int) { m->exit_super(); };
        edge(prev, done);
        return s;
    }

    Step* plan(shared_ptr<vector<Seg>> segs, uint32_t id, bool mtp = true, shared_ptr<Chain> after = {}, shared_ptr<Chain> sig = {}) {
        if (stages.size() == 1 && segs->size() == 1 && (int)(*segs)[0].tok.size() > TMAX)
            return plan_super(std::move(segs), id, mtp, std::move(after), std::move(sig));
        heap::Scope scope(heap::Scheduler);
        auto* s = new Step;
        s->id = id;
        s->wave = wave;
        s->t0 = now_ns();

        vector<Seg>& sg = *segs;
        Meta& M = *stages[0]->hm;
        meta_init(M);
        int T = 0, nsample = 0;
        bool fresh = false;
        auto tok = make_shared<vector<int>>();
        auto img = make_shared<vector<const float*>>();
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
            for (int k = 0; k < 3; k++) {
                const int p = p0 - 1 - k, nt = (int)g.sq->toks.size();
                g.prev[k] = p < 0 ? -1 : p < nt ? g.sq->toks[p] : g.sq->ahead[p - nt];
            }
            for (int k = 0; k < n; k++) {
                M.pos[T + k] = M.rp[T + k][0] = M.rp[T + k][1] = M.rp[T + k][2] = p0 + k;
                M.slot[T + k] = g.sq->slot;
                M.tseg[T + k] = i;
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
            if (g.prompt)
                s->prefill += n;
        }

        M.T = T;
        for (size_t k = 1; k < stages.size(); k++)
            memcpy(stages[k]->hm, &M, meta_bytes(M));
        s->tokens = T;
        s->result = nsample;
        const int nlog = M.nlog;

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

        if (sig)   // no n-gram history: nothing waits on it
            sig->signal(NL + 2);

        // without an MTP pass the later step's waits for none
        auto no_mtp = [&] {
            if (sig)
                sig->signal(NL);
            return s;
        };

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

        auto cpun = [&](Kind k, int l, int items, function<void(int)> fn) {
            Job* j = add_job(s, stages[0]->cpu, k, l);
            j->items = items;
            j->cpu = [fn](Job&, int i) { fn(i); };
            return j;
        };

        // per stage: the step's metadata and (new sequences) their state reset, ahead of its first compute job
        vector<vector<Job*>> pre(stages.size());
        for (size_t k = 0; k < stages.size(); k++) {
            Model* m = stages[k];
            pre[k].push_back(copy(*m, C_META, -1, 1, m->md, m->hm, meta_bytes(*m->hm)));
            if (fresh)
                pre[k].push_back(gpu(*m, K_LOAD, -1, [m, segs](cudaStream_t q) {
                    for (auto& g : *segs)
                        if (g.fresh)
                            m->reset(g.sq->slot, q);
                }));
        }

        auto enter = [&](Model* m, Job* j) {
            const size_t k = std::find(stages.begin(), stages.end(), m) - stages.begin();
            for (Job* p : pre[k])
                edge(p, j);
            pre[k].clear();
        };

        // the embedding on IO workers, up to stage 0
        Model* m0 = stages[0];
        const int nr = (T + Model::ER - 1) / Model::ER;
        Job* emb = cpun(K_EMBED, -1, nr,
                        [m0, tok, img, T](int i) { m0->embed(tok->data(), img->data(), i * Model::ER, std::min(T, (i + 1) * Model::ER)); });
        emb->lane = m0->xc->io;
        Job* prev = copy(*m0, C_EMBED, -1, 1, m0->R, m0->hR, (size_t)T * DR * 4);
        edge(emb, prev);

        Job* last_routing = nullptr;
        for (int l = 0; l < NL; l++) {
            Model* m = &at(l);

            // stage boundary: the residual through this stage's pinned staging, bf16 packed into the stages' half scratch
            if (l == m->l0 && l > 0) {
                Model* src = &at(l - 1);
                const int rf = residual;
                const size_t rb = (size_t)T * DR * (rf ? 2 : 4);
                if (rf) {
                    Job* pack = gpu(*src, K_COPY, l, [src, T](cudaStream_t q) { op_to_half(src->R, (uint16_t*)src->half, (size_t)T * DR, true, q); });
                    pack->what = C_RESIDUAL;
                    edge(prev, pack);
                    prev = pack;
                }

                Job* down = copy(*src, C_RESIDUAL, l, 2, m->hR, rf ? (const void*)src->half : src->R, rb);
                edge(prev, down);
                Job* up = copy(*m, C_RESIDUAL, l, 1, rf ? (void*)m->half : m->R, m->hR, rb);
                edge(down, up);
                prev = up;
                if (rf) {
                    Job* unpack = gpu(*m, K_COPY, l, [m, T](cudaStream_t q) { op_from_half((const uint16_t*)m->half, m->R, (size_t)T * DR, true, q); });
                    unpack->what = C_RESIDUAL;
                    enter(m, unpack);
                    edge(up, unpack);
                    prev = unpack;
                }
                if (src->l0 == 0) {
                    Job* p0 = add_job(s, stages[0]->cpu, K_PLAN, l);
                    p0->cpu = [s](Job&, int) {
                        s->past0 = true;
                        g_inbox.wake();
                    };

                    edge(down, p0);
                }
            }

            static const bool stream_on = [] {
                const char* v = getenv("FB_M5N_STREAM");
                return !v || atoi(v) != 0;
            }();
            const bool use_stream = is_moe(l) && stream_on && s->prefill >= 64 && T >= 64 && m->xslab[0] &&
                                    (int)m->xc->L[l].ex.size() < NE;
            const bool host = is_moe(l) && !use_stream && m->staged(T);
            if (is_dense(l) && m->staged(T)) {
                Job* dn = gpu(*m, K_QSA, l, [m, l, T](cudaStream_t q) {
                    m->run(l * 8 + 7, T, q, [=](cudaStream_t sq) {
                        m->mixer(l, T, sq);
                        m->route(l, T, sq, false);
                        m->combine(l, T, sq);
                    });
                });
                enter(m, dn);
                edge(prev, dn);
                chained(dn, l);
                prev = dn;
                continue;
            }

            Job* mix = nullptr;
            if (!is_moe(l)) {
                mix = gpu(*m, K_QSA, l, [m, l, T](cudaStream_t q) { m->run(l * 8, T, q, [=](cudaStream_t sq) { m->mixer(l, T, sq); }); });
                enter(m, mix);
                edge(prev, mix);
                chained(mix, l);
                prev = mix;
                if (FFNS[l] == '.')
                    continue;
            }

            Job* rt = nullptr;
            if (host && l > m->l0 && is_moe(l - 1) && prev) {
                // fuse combine(l-1) + route(l) into one CUDA graph (eliminates host round-trip before CPU wakeup)
                prev->gpu = [m, l, T](Job&, void* st) {
                    m->run(l * 8 + 4, T, (cudaStream_t)st, [=](cudaStream_t sq) {
                        m->combine(l - 1, T, sq);
                        m->route(l, T, sq, true);
                    });
                };
                rt = prev;
            } else if (host && l > m->l0 && FFNS[l - 1] == '.' && prev) {
                // fuse mixer(l-1) + route(l) into one CUDA graph
                prev->gpu = [m, l, T](Job&, void* st) {
                    m->run(l * 8 + 5, T, (cudaStream_t)st, [=](cudaStream_t sq) {
                        m->mixer(l - 1, T, sq);
                        m->route(l, T, sq, true);
                    });
                };
                rt = prev;
            } else {
                rt = gpu(*m, K_ROUTE, l, [m, l, T](cudaStream_t q) {
                    m->run(l * 8 + 1, T, q, [=](cudaStream_t sq) { m->route(l, T, sq, m->staged(T)); });
                });
                if (is_moe(l)) {
                    // shortcut-first: route() reads pre-mixer R so CPU experts & H2D run in parallel with mixer + shared_moe
                    enter(m, rt);
                    edge(prev, rt);
                } else {
                    edge(mix, rt);
                }
            }

            Job* cpu_sum = nullptr;
            Job* gx = nullptr;
            shared_ptr<Model::Moe> stream_mo;
            shared_ptr<vector<int>> slist;
            Job* cb = gpu(*m, K_COMBINE, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 3, T, q, [=](cudaStream_t sq) { m->combine(l, T, sq); }); });
            if (is_moe(l)) {
                if (!host && last_routing && last_routing->lane == rt->lane)
                    edge(last_routing, rt);
                if (host) {
                    gx = gpu(*m, K_EXPERTS, l, [m, l, T](cudaStream_t q) {
                        m->run(l * 8 + 6, T, q, [=](cudaStream_t sq) {
                            m->mixer(l, T, sq);
                            m->shared_moe(l, T, sq);
                        });
                    });
                    edge(rt, gx);
                    chained(gx, l);
                } else {
                    mix = gpu(*m, K_QSA, l, [m, l, T](cudaStream_t q) { m->run(l * 8, T, q, [=](cudaStream_t sq) { m->mixer(l, T, sq); }); });
                    edge(rt, mix);
                    chained(mix, l);
                    gx = gpu(*m, K_EXPERTS, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 2, T, q, [=](cudaStream_t sq) { m->shared_moe(l, T, sq); }); });
                    edge(mix, gx);
                }
                if ((int)m->xc->L[l].ex.size() == NE) {
                    m->xc->n_hit += T * TOPK;
                    m->xc->n_all += T * TOPK;
                } else {
                    auto mo = make_shared<Model::Moe>();
                    int nw = 0;
                    for (CpuLane* c : m->xc->lane)
                        nw += c->workers;
                    if (host) {
                        cpu_sum = cpu_experts(s, m, mo, l, T, rt, [=] { m->routing(*mo, l, T, nw, m->xc->tail && !s->prefill); });
                    } else {
                        Job* to_cpu = add_job(s, m->g, K_COPY, l, 2);
                        to_cpu->what = C_TO_CPU;
                        to_cpu->gpu = [m, l, T](Job&, void* st) {
                            const size_t A = (size_t)T * TOPK, o = l * Model::a2();
                            CK(cudaMemcpyAsync(m->hids + o, m->ids, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                            CK(cudaMemcpyAsync(m->hwts + o, m->wts, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                            CK(cudaMemcpyAsync(m->hpos + o, m->pos, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                            CK(cudaMemcpyAsync(m->hxf, m->zl, (size_t)T * DL * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                        };

                        to_cpu->aux = (uint32_t)((size_t)T * (3 * TOPK * 4 + DL * 4));
                        edge(rt, to_cpu);
                        last_routing = to_cpu;
                        if (use_stream) {
                        stream_mo = mo;
                        slist = make_shared<vector<int>>();
                        auto srows = make_shared<vector<int>>();
                        Job* count = add_job(s, m->cpu, K_ROUTE, l);
                        edge(to_cpu, count);
                        edge(count, cb);
                        Job* after_gx = nullptr;
                        if (gx) {
                            after_gx = add_job(s, m->cpu, K_ROUTE, l);
                            after_gx->items = 0;
                            edge(gx, after_gx);
                            edge(count, after_gx);
                        }
                        // CPU computes the light split after count populates mo
                        cpu_sum = cpu_experts(s, m, mo, l, T, count, [] {});
                        count->cpu = [s, m, mo, slist, srows, l, T, nw, after_gx, cb, count](Job&, int) {
                            m->routing(*mo, l, T, nw, false, slist.get(), srows.get());
                            const int n = (int)slist->size();
                            if (!n)
                                return;

                            const size_t before = s->jobs.size();
                            const size_t xb = m->xc->L[l].bytes, pay = m->xc->L[l].payload();
                            const bool had_res = !m->xc->L[l].ex.empty();
                            static const bool zc_on = [] {
                                const char* v = getenv("FB_M5N_ZEROCOPY");
                                return !v || atoi(v) != 0;
                            }();
                            const bool zc = zc_on && m->xc->full && m->xc->host_pinned[l];
                            vector<Job*> h2d_jobs, comp_jobs;
                            for (int b = 0, i0 = 0; i0 < n; b++, i0 += Model::SB) {
                                const int cnt = std::min(Model::SB, n - i0);
                                const int buf = b & 1;
                                int ab = 0;
                                for (int k = 0; k < cnt; k++)
                                    ab += (*srows)[i0 + k];

                                Job* stg = add_job(s, m->xc->io, K_LOAD, l);
                                stg->items = zc ? 0 : cnt;
                                stg->prep = [m, slist, i0, cnt, buf](Job&) {
                                    std::fill(m->hxmap[buf], m->hxmap[buf] + NE, -1);
                                    for (int k = 0; k < cnt; k++)
                                        m->hxmap[buf][(*slist)[i0 + k]] = k;
                                };
                                if (!zc)
                                    stg->cpu = [m, slist, l, i0, buf, xb, pay](Job&, int k) {
                                        const int e = (*slist)[i0 + k];
                                        uint8_t* dst = m->hxslab[buf] + (size_t)k * xb;
                                        if (m->xc->full) {
                                            memcpy(dst, m->xc->preloaded(l, e), pay);
                                        } else {
                                            auto bl = m->xc->bundle(l, e, true, true);
                                            memcpy(dst, bl->data(), pay);
                                        }
                                    };

                                Job* up = add_job(s, m->g, K_COPY, l, 1);
                                up->what = C_XIN;
                                up->aux = (uint32_t)((size_t)cnt * (zc ? pay : xb) + NE * 4);
                                up->gpu = [m, slist, l, i0, buf, cnt, xb, pay, zc](Job&, void* st) {
                                    auto q = (cudaStream_t)st;
                                    if (zc) {
                                        for (int k = 0; k < cnt; k++)
                                            CK(cudaMemcpyAsync(m->xslab[buf] + (size_t)k * xb, m->xc->preloaded(l, (*slist)[i0 + k]), pay,
                                                               cudaMemcpyHostToDevice, q));
                                    } else {
                                        CK(cudaMemcpyAsync(m->xslab[buf], m->hxslab[buf], (size_t)cnt * xb, cudaMemcpyHostToDevice, q));
                                    }
                                    CK(cudaMemcpyAsync(m->xmap[buf], m->hxmap[buf], NE * 4, cudaMemcpyHostToDevice, q));
                                };

                                Job* cmp = add_job(s, m->g, K_EXPERTS, l, 0);
                                const bool accum = had_res || b > 0;
                                cmp->gpu = [m, l, T, buf, cnt, ab, accum](Job&, void* st) {
                                    m->moe_stream(l, T, buf, cnt, ab, accum, (cudaStream_t)st);
                                };

                                if (b < 2)
                                    edge(count, stg);
                                else
                                    edge(h2d_jobs[b - 2], stg);
                                edge(stg, up);
                                if (b >= 1)
                                    edge(h2d_jobs[b - 1], up);
                                if (b >= 2)
                                    edge(comp_jobs[b - 2], up);
                                edge(up, cmp);
                                if (b == 0) {
                                    if (after_gx)
                                        edge(after_gx, cmp);
                                } else {
                                    edge(comp_jobs[b - 1], cmp);
                                }

                                h2d_jobs.push_back(up);
                                comp_jobs.push_back(cmp);
                            }

                            edge(comp_jobs.back(), cb);
                            s->left += (int)(s->jobs.size() - before);
                        };

                        cb->gpu = [m, mo, slist, l, T](Job&, void* st) {
                            auto q = (cudaStream_t)st;
                            CK(cudaMemsetAsync(m->nmiss, mo->used.empty() ? 0 : 1, sizeof(int), q));
                            m->combine(l, T, q, !slist->empty());
                        };
                    } else {
                        cpu_sum = cpu_experts(s, m, mo, l, T, to_cpu, [=] { m->routing(*mo, l, T, nw, m->xc->tail && !s->prefill); });
                    }
                    }
                }
            }

            edge(gx ? gx : rt, cb);
            if (cpu_sum)
                edge(cpu_sum, cb);
            prev = cb;
        }

        // the head, its logits (or each row's candidates) to the CPU, then sampling
        Model* h = &last();
        bool cand = qfn::sample_cands && nsample > 0;
        for (Seg& g : sg)
            cand &= !g.sample || g.sq->plain(Model::CAND_K);

        // the followed sequence's last rows of the residual to g_mind, ahead of the head, there as its read before the norm
        // (Residual view)
        if (const uint32_t id = g_mind.id; id && h->hmind) {
            int r = 0;
            for (const Seg& g : sg) {
                r += (int)g.tok.size();
                if (g.sq->id != id)
                    continue;

                const int n = std::min((int)g.tok.size(), Mind::STEP), a = r - n;
                Job* down = gpu(*h, K_HEAD, -1, [h, a, n](cudaStream_t q) {
                    CK(cudaMemcpyAsync(h->hmind, h->R + (size_t)a * DR, (size_t)n * DR * 4, cudaMemcpyDeviceToHost, q));
                });
                edge(prev, down);
                prev = down;
                Job* put = add_job(s, stages[0]->cpu, K_HEAD, -1);
                put->cpu = [h, tok, id, a, n](Job&, int) {
                    vector<float> x((size_t)n * D);
                    h->mix(h->hmind, x.data(), n);
                    g_mind.put(id, h->hm->pos + a, tok->data() + a, x.data(), n);
                };
                edge(down, put);
                break;
            }
        }

        // FB_MIND_DUMP=<file>: every row's read before the norm appended, int32 position, token, slot, then D f32, as the dense
        // models' (fitting Residual view's maps)
        if (static const char* dump = getenv("FB_MIND_DUMP"); dump) {
            Job* dj = add_job(s, stages[0]->cpu, K_HEAD, -1);
            dj->cpu = [h, tok, T](Job&, int) {
                vector<float> r((size_t)T * DR), v((size_t)T * D);
                int d0 = 0;
                CK(cudaGetDevice(&d0));
                CK(cudaSetDevice(h->g->device));
                CK(cudaMemcpy(r.data(), h->R, r.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaSetDevice(d0));
                h->mix(r.data(), v.data(), T);
                static std::mutex mu;
                lock_guard lk(mu);
                if (FILE* f = fopen(dump, "ab")) {
                    for (int t = 0; t < T; t++) {
                        const int32_t q[3] = { h->hm->pos[t], (*tok)[t], h->hm->slot[t] };
                        fwrite(q, 4, 3, f);
                        fwrite(v.data() + (size_t)t * D, 4, D, f);
                    }
                    fclose(f);
                }
            };
            edge(prev, dj);
            prev = dj;
        }

        if (nlog) {
            Job* hd = gpu(*h, K_HEAD, -1, [h, nlog, cand](cudaStream_t q) {
                if (cand) {
                    h->run(NL * 8 + 6, nlog, q, [=](cudaStream_t sq) { h->head_cand(nlog, sq); });
                    const size_t n = (size_t)nlog * Model::CCAP * 4;
                    CK(cudaMemcpyAsync(h->hccnt, h->ccnt, (size_t)nlog * 4, cudaMemcpyDeviceToHost, q));
                    CK(cudaMemcpyAsync(h->hcval, h->cval, n, cudaMemcpyDeviceToHost, q));
                    CK(cudaMemcpyAsync(h->hcidx, h->cidx, n, cudaMemcpyDeviceToHost, q));
                } else {
                    h->run(NL * 8, nlog, q, [=](cudaStream_t sq) { h->head(nlog, sq); });
                }
            });
            edge(prev, hd);
            if (cand) {
                if (!nsample)
                    return no_mtp();
                prev = hd;
            } else {
                Job* logits_d2h = copy(*h, C_LOGITS, -1, 2, h->hlogits, h->logits, (size_t)nlog * NV * 4);
                edge(hd, logits_d2h);
                if (!nsample)
                    return no_mtp();
                prev = logits_d2h;
            }
        }

        auto idx = make_shared<vector<int>>();
        for (int i = 0; i < (int)sg.size(); i++)
            if (sg[i].sample)
                idx->push_back(i);
        const bool run_mtp = h->has_mtp && mtp;
        const bool fuse_mtp_in = run_mtp && nsample == 1;
        Job* smp = add_job(s, stages[0]->cpu, K_HEAD, -1);
        smp->items = nsample;
        smp->cpu = [h, segs, idx, cand, fuse_mtp_in](Job&, int i) {
            Seg& g = (*segs)[(*idx)[i]];
            thread_local vector<float> row(NV);
            auto at = [&](int k) { return (const float*)h->hlogits + (size_t)(g.lrow0 + k) * NV; };
            auto ban = [&](const float* lo, int k) {
                return g.sq->adjust(lo, row, g.tok, g.draft >= 0 ? k + 1 : (int)g.tok.size(), k, g.out);
            };
            auto draw = [&](int k) {
                return cand ? h->sample_cand(g.lrow0 + k, g.sq->smp, g.sq->rng) : Model::sample(ban(at(k), k), g.sq->smp, g.sq->rng);
            };

            if (g.draft >= 0) {   // speculative: each row sampled as usual, a draft kept only if it comes out
                g.out = draw(0);
                g.outs.assign(1, g.out);
                for (int k = 1; k < (int)g.tok.size() && g.outs[k - 1] == g.tok[k]; k++)
                    g.outs.push_back(draw(k));
                g.acc = (int)g.outs.size();
                if (g.acc >= 2)
                    g.out2 = g.outs[1];
            } else {
                g.out = draw(g.nlog - 1);
            }
            if (fuse_mtp_in)
                h->mtp_meta(*segs);
        };

        edge(prev, smp);
        if (gate)
            edge(gate, smp);
        if (!run_mtp)
            return no_mtp();

        // the MTP pass (Model::mtp_meta's rows), then the drafts to their segments: the chain's while the draft head is sure
        // enough of each
        Job* mtp_ready = smp;
        if (!fuse_mtp_in) {
            Job* mtp_in = add_job(s, stages[0]->cpu, K_MTP, -1);
            mtp_in->cpu = [h, segs](Job&, int) { h->mtp_meta(*segs); };
            edge(smp, mtp_in);
            mtp_ready = mtp_in;
        }
        Job* mtp_done = nullptr;
        if (h->mtp.exp_cpu) {
            Job* prev_m = mtp_ready;
            for (int lv = 0; lv < h->depth; lv++) {
                Job* pre_m = gpu(*h, K_MTP, -1, [h, lv](cudaStream_t q) {
                    if (!h->mtp_rows || (lv > 0 && (!h->mtp_drafts || lv >= h->mtp_levels)))
                        return;
                    if (lv == 0) {
                        CK(cudaMemcpyAsync(h->mm, h->hmm, meta_bytes(*h->hmm), cudaMemcpyHostToDevice, q));
                        CK(cudaMemcpyAsync(h->mrow, h->hmrow, (size_t)h->mtp_rows * 4, cudaMemcpyHostToDevice, q));
                        CK(cudaMemcpyAsync(h->me, h->hme, (size_t)h->mtp_rows * D * 4, cudaMemcpyHostToDevice, q));
                        for (int k = 0; k < h->mtp_levels && h->mtp_drafts; k++)
                            CK(cudaMemcpyAsync(h->mq + k, h->hmq + k, meta_bytes(h->hmq[k]), cudaMemcpyHostToDevice, q));
                        h->run(h->mtp_key_pre(0), h->mtp_rows, q, [h](cudaStream_t st) { h->mtp_pre(0, st); });
                    } else {
                        h->run(h->mtp_key_pre(lv), h->mtp_drafts, q, [h, lv](cudaStream_t st) { h->mtp_pre(lv, st); });
                    }
                });
                edge(prev_m, pre_m);

                Job* mid_m = gpu(*h, K_MTP, -1, [h, lv](cudaStream_t q) {
                    if (!h->mtp_rows || !h->mtp_drafts || lv >= h->mtp_levels)
                        return;
                    h->run(h->mtp_key_mid(lv), h->mtp_drafts, q, [h, lv](cudaStream_t st) { h->mtp_attn_sh(lv, st); });
                });
                edge(pre_m, mid_m);

                Job* cpu_m = add_job(s, stages[0]->cpu, K_MTP, -1);
                cpu_m->prep = [h, lv](Job& j) {
                    if (!h->mtp_rows || !h->mtp_drafts || lv >= h->mtp_levels) {
                        j.items = 0;
                        return;
                    }
                    h->mtp_cpu_prep(h->mtp_drafts);
                    j.items = h->mtp_drafts * TOPK;
                };
                cpu_m->cpu = [h](Job&, int i) { h->mtp_cpu_item(i); };
                edge(pre_m, cpu_m);

                Job* sum_m = add_job(s, stages[0]->cpu, K_MTP, -1);
                sum_m->prep = [h, lv](Job& j) { j.items = (!h->mtp_rows || !h->mtp_drafts || lv >= h->mtp_levels) ? 0 : 1; };
                sum_m->cpu = [h](Job&, int) { h->mtp_cpu_sum(h->mtp_drafts); };
                edge(cpu_m, sum_m);

                Job* post_m = gpu(*h, K_MTP, -1, [h, lv](cudaStream_t q) {
                    if (!h->mtp_rows || !h->mtp_drafts || lv >= h->mtp_levels)
                        return;
                    h->run(h->mtp_key_post(lv), h->mtp_drafts, q, [h, lv](cudaStream_t st) { h->mtp_post(lv, st); });
                    if (lv == h->mtp_levels - 1) {
                        const size_t n = (size_t)LMAX * (h->mtp_levels - 1) + h->mtp_drafts;
                        CK(cudaMemcpyAsync(h->hdids, h->dids, n * 4, cudaMemcpyDeviceToHost, q));
                        if (h->mtp_levels > 1)
                            CK(cudaMemcpyAsync(h->hdprob, h->dprob, n * 4, cudaMemcpyDeviceToHost, q));
                    }
                });
                edge(mid_m, post_m);
                edge(sum_m, post_m);
                prev_m = post_m;
            }
            mtp_done = prev_m;
            chained(mtp_done, NL);
        } else {
            Job* mtp_run = gpu(*h, K_MTP, -1, [h](cudaStream_t q) {
                if (!h->mtp_rows)
                    return;
                CK(cudaMemcpyAsync(h->mm, h->hmm, meta_bytes(*h->hmm), cudaMemcpyHostToDevice, q));
                CK(cudaMemcpyAsync(h->mrow, h->hmrow, (size_t)h->mtp_rows * 4, cudaMemcpyHostToDevice, q));
                CK(cudaMemcpyAsync(h->me, h->hme, (size_t)h->mtp_rows * D * 4, cudaMemcpyHostToDevice, q));
                for (int lv = 0; lv < h->mtp_levels && h->mtp_drafts; lv++)
                    CK(cudaMemcpyAsync(h->mq + lv, h->hmq + lv, meta_bytes(h->hmq[lv]), cudaMemcpyHostToDevice, q));
                h->run(h->mtp_key(), h->mtp_rows, q, [h](cudaStream_t st) { h->mtp_layer(st); });
                if (h->mtp_drafts) {
                    const size_t n = (size_t)LMAX * (h->mtp_levels - 1) + h->mtp_drafts;
                    CK(cudaMemcpyAsync(h->hdids, h->dids, n * 4, cudaMemcpyDeviceToHost, q));
                    if (h->mtp_levels > 1)
                        CK(cudaMemcpyAsync(h->hdprob, h->dprob, n * 4, cudaMemcpyDeviceToHost, q));
                }
            });

            edge(mtp_ready, mtp_run);
            chained(mtp_run, NL);
            mtp_done = mtp_run;
        }
        Job* to_segs = add_job(s, stages[0]->cpu, K_MTP, -1);
        to_segs->cpu = [h, segs](Job&, int) {
            for (Seg& g : *segs) {
                if (g.mfull < 0)
                    continue;
                g.mdraft = h->hdids[g.mfull];
                g.mmore.clear();
                for (int lv = 1; lv <= g.mchain && h->hdprob[lv * LMAX + g.mfull] >= qfn::mtp_min_p; lv++)
                    g.mmore.push_back(h->hdids[lv * LMAX + g.mfull]);
            }
        };

        edge(mtp_done, to_segs);
        return s;
    }
};

}   // namespace m5n
