#pragma once
// GLM 5.3 Flash (GLM, llama.cpp's glm5-next) on the runtime, with QFN's machinery (rt/qfn.h): pipeline stages by layer
// range, the hottest experts resident and the misses on the CPU, one step per wave of segments, QFN's recurrent-state
// buffers for drafts and its DFlash2 drafter. The forward pass (RUNTIME.md 2.5):
//   R_c = E[tok] (4 copies); per layer: the mixer (KDA, or every 4th layer sparse latent attention), then the FFN, each
//   between its hyper-connection read and write. A sublayer's coefficients (pre, post, comb) come from R; its input
//   collapses R with its own pre, its output y goes back as R_k = post_k y + sum_j comb_jk R_j (DSF's, without the lag).
//   logits = W_out RMSNorm(mean_c R_c)
//   KDA: q, k, v = SiLU(causal conv4(W x)), q and k L2-normed per head of 128 (64 heads); the gated delta rule with a
//   decay per channel exp(-5 sigmoid((W_fb W_fa x + dt_bias) exp(A_log))); out = W_o (RMSNorm(o) sigmoid(W_gb W_ga x))
//   attention: MLA without rotary dims, 64 heads over one 512-wide latent (K = V; W_k_b absorbed into q, W_v_b applied
//   to each head's output), scores / 16; a query sees every position while it has up to 512 complete pools of 4, else
//   the 512 pools its indexer scores best (pooled index keys: a softmax-gated mix of a pool's 4 keys) and its tail
//   FFN: dense SwiGLU in layers 0 - 2; then 8 of 288 experts by sigmoid scores with a bias plus a shared expert; every
//   SwiGLU clamped at 10
// The state of a slot: the KDA states and convolution tails, in QFN's buffers (a step with drafts writes the state after
// each of them); a KV page holds each attention layer's latents, index keys, pool gates and pooled keys of its 128
// positions.
#include "qfn.h"
#include "glm_ops.h"
#include "../model/glm-5.3-flash.h"

namespace glm {
using fbr::Tensor;
using qfn::Chain;
using qfn::deq;
using qfn::Sampling;
using qfn::Seg;
using qfn::Seq;
using qfn::Wt;

using XCache = ExpertCacheT<NL, NE, FF, D>;   // (layers 0 - 2: none)

inline int &TMAX = step_tokens, &LMAX = step_rows;   // tokens, logit rows a step
constexpr int QC = 16;                // indexer queries a pass (its score rows)
inline int& CTX = context_tokens;

// One wave's view of one pipeline stage, as qfn::Model's: layers l0 .. l1 - 1 on one GPU
struct Model {
    struct Layer {
        Wt attn_norm, ffn_norm;
        Wt hc_fn[2], hc_base[2], hc_scale[2];   // hyper-connection coefficients of the mixer and of the FFN
        Wt wq, wk, wv, cq, ck, cv;              // KDA: q, k, v and their convolutions
        Wt fa, fb, ga, gb, beta, A, dtb, onorm; // KDA: the decay's and the output gate's low-rank pairs, beta, the decay's
                                                // A and bias, the output norm
        Wt wo;                                  // the mixer's output
        Edit mix_edit, sh_edit;                 // the abliteration's edits of it and of the shared expert's (a dense layer's FFN's)
        Wt q_a, q_norm, q_b, kv, kv_norm, kb, vb;   // attention: low-rank q, the latent, the absorbed k and v halves
        Wt ik, ik_norm, ik_bias, ig, ape, iq, iproj;   // the indexer: keys, their norm, pool gates and positions, q, head weights
        Wt gate, up, down;                      // dense layers' FFN
        Wt router, bias;                        // routing, its selection bias
        Wt sh_gate, sh_up, sh_down;             // shared expert
    };

    TensorCache& tc;
    GpuLane* g;
    CpuLane* cpu;
    XCache* xc;
    int l0 = 0, l1 = NL;
    int nslot = 1;
    int npage = 32;

    // hyperparameters
    float eps = 1e-5f, heps = 1e-6f, leps = 1e-6f;   // RMSNorm, hyper-connections, the index keys' LayerNorm
    int iters = 20;                                   // Sinkhorn iterations
    float clamp = 10, rscale = 2.5f, lb = -5;         // SwiGLU clamp, routing weight scale, KDA's decay bound

    Layer L[NL];
    Wt out_norm, out;

    // ---- device workspace (this wave's), rows of up to TMAX + 2 tokens
    float* R;               // the residual: 4 copies of D a token
    float *mixa, *mixf;     // the mixer's and the FFN's coefficients, MIX a token
    float* raw;             // the coefficients' projection
    float *x, *y;           // a sublayer's input and output
    float *kq, *kk, *kvv, *kf, *kg, *kr, *kbt, *ky;   // KDA: q, k, v, the decay gate, the output gate, a rank-128 row, beta, out
    float *qr, *q, *qa;     // attention: q's low rank, q, q absorbed
    float *lat, *ikb, *igb; // the latents, index keys, pool gates
    float *iq, *iw, *isc;   // the indexer's q, head weights, score rows (QC of the context's pools)
    int* sel;               // each query's pools (ITOP)
    float *o, *ov, *part;   // the heads' latent outputs, their values, the attention's split sums
    float* lg;              // router logits
    int* ids;
    float* wts;
    int *pos, *ng, *gslot, *goff, *rows, *tiles, *nmiss;
    float* xs;               // NVFP4 experts' second scales (else 1): [layer][gate, up, down][expert]
    float *xf, *hg, *hu, *ys;   // the FFN input, the shared expert (dense layers: their FFN)
    float *gu, *hh, *yd, *yg;   // the resident experts
    float *Rg, *xh;             // the head's rows
    float* logits = nullptr;
    Meta* md;
    CuAct act{};

    // sampling candidates (last stage), as QFN's
    static constexpr int CAND_K = 256, CCAP = 2048;
    uint32_t *chist = nullptr, *csel = nullptr;
    float *cval = nullptr, *hcval = nullptr;
    int *cidx = nullptr, *ccnt = nullptr, *hcidx = nullptr, *hccnt = nullptr;

    // ---- the sequence state of nslot slots (wave 0's; strides in elements), as qfn::Model's
    void* S = nullptr;       // KDA states [buffer][layer][head][k 128][v 128], format sfmt
    float* ctail = nullptr;  // convolution tails [buffer][layer][q, k, v][3][KQ]
    void* kvp = nullptr;     // [layer][page][GLM_PAGE], format kvt
    int kvt = KV_F16;
    int sfmt = 2;
    int n2 = 0;                                                  // slots with more than one state buffer
    int nbuf = std::max(qfn::mtp_depth, qfn::copy_depth) + 1;    // a chain slot's buffers
    int nc() const { return std::min(n2, qfn::mtp_chain); }
    size_t sS = 0, sC = 0;   // per state buffer: KDA states, convolution tails
    bool has_mtp = false;    // (the MTP layer: not yet)
    vector<int> dvoc;
    int sbytes() const { return sfmt ? 2 : 4; }

    // the DFlash2 drafter (dflash): every stage taps its target layers' inputs (the mean of R's copies)
    using Df = qfn::Dflash<dfl::Glm>;
    Df df;
    bool df_on() const { return qfn::dflash && l1 == NL; }   // this stage runs it

    // ---- pinned host staging
    float* hR;    // the residual: the embedding, or the previous stage's
    float* hxf;   // the CPU experts' input rows
    float* hyr;   // their sum (mapped: the combine reads it)
    float* hlogits = nullptr;
    float* hwts;
    int *hids, *hpos;
    Meta* hm;

    vector<float> hxs;   // xs for the CPU experts (empty: no scales)

    int graph_max = 16;
    GraphCache graphs;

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
        const size_t nk = kda_before(l1) - kda_before(l0);
        sS = nk * KH * KD * KD;
        sC = nk * 9 * KQ;
    }

    int natt() const { return attn_before(l1) - attn_before(l0); }

    template <class F> void state_buffers(F dv) {
        sizes();
        const size_t nb = sbuf_first(nslot, n2, nc(), nbuf);   // state buffers
        S = dv(sS * nb * sbytes() / 4 + 1, "KDA recurrent state");
        ctail = dv(sC * nb + 1, "Convolution tails");
        kvp = dv(((size_t)natt() * npage * GLM_PAGE * kv_bytes(kvt) + 3) / 4 + 1, "KV cache: latents and index keys");
        if (df_on())
            df.state_buffers(dv, n2);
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
        df.ring = w0.df.ring;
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
        mixa = dv(T2 * MIX, "workspace: mixa");
        mixf = dv(T2 * MIX, "workspace: mixf");
        raw = dv(T2 * MIX, "workspace: raw");
        x = dv(T2 * D, "workspace: x");
        y = dv(T2 * D, "workspace: y");
        if (kda_before(l1) > kda_before(l0)) {
            kq = dv(T2 * KQ, "workspace: KDA q");
            kk = dv(T2 * KQ, "workspace: KDA k");
            kvv = dv(T2 * KQ, "workspace: KDA v");
            kf = dv(T2 * KQ, "workspace: KDA decay");
            kg = dv(T2 * KQ, "workspace: KDA gate");
            kr = dv(T2 * KD, "workspace: KDA rank");
            kbt = dv(T2 * KH, "workspace: KDA beta");
            ky = dv(T2 * KQ, "workspace: KDA out");
        }
        if (natt()) {
            qr = dv(T2 * QR, "workspace: qr");
            q = dv(T2 * AH * AQ, "workspace: q");
            qa = dv(T2 * AH * AD, "workspace: qa");
            lat = dv(T2 * AD, "workspace: lat");
            ikb = dv(T2 * ID, "workspace: ik");
            igb = dv(T2 * ID, "workspace: ig");
            iq = dv(T2 * IH * ID, "workspace: iq");
            iw = dv(T2 * IH, "workspace: iw");
            isc = dv((size_t)QC * (CTX / POOL), "Indexer scores");
            sel = (int*)dv(T2 * ITOP, "workspace: sel");
            o = dv(T2 * AH * AD, "workspace: o");
            ov = dv(T2 * AH * AQ, "workspace: ov");
            part = dv(GLM_PART, "Attention split sums");
        }
        lg = dv(T2 * NE, "workspace: lg");
        xf = dv(T2 * D, "workspace: xf");
        hg = dv(T2 * (l0 < NDENSE ? DFF : FF), "workspace: hg");
        hu = dv(T2 * (l0 < NDENSE ? DFF : FF), "workspace: hu");
        ys = dv(T2 * D, "workspace: ys");
        if (l1 == NL) {
            logits = dv((LMAX + 2) * (size_t)NV, "Logits");
            Rg = dv(LMAX * (size_t)DR, "workspace: Rg");
            xh = dv(LMAX * (size_t)D, "workspace: xh");
            chist = (uint32_t*)dv(LMAX * CAND_BINS, "Sampling candidates");
            csel = (uint32_t*)dv(LMAX * 3, "Sampling candidates");
            cval = dv(LMAX * CCAP, "Sampling candidates");
            cidx = (int*)dv(LMAX * CCAP, "Sampling candidates");
            ccnt = (int*)dv(LMAX, "Sampling candidates");
            if (chist) {
                int d0 = 0;
                CK(cudaGetDevice(&d0));
                CK(cudaSetDevice(g->device));
                CK(cudaMemset(chist, 0, (size_t)LMAX * CAND_BINS * 4));
                CK(cudaSetDevice(d0));
            }
        }

        const size_t AQN = (size_t)std::max({ AH * AQ, KQ, DFF, df_on() ? dfl::NT * D : 0 });   // the widest quantized input (DFlash2: its taps')
        act.q = (int8_t*)dv(T2 * AQN / 4, "workspace: act.q");
        act.s = dv(T2 * AQN / 32, "workspace: act.s");
        act.m = dv(T2 * AQN / 16, "workspace: act.m");
        const size_t A2 = a2();
        wts = dv(A2, "workspace: wts");
        gu = dv(A2 * 2 * FF, "Expert gate/up rows");
        hh = dv(A2 * FF, "Expert hidden rows");
        yd = dv(A2 * D, "Expert output rows");
        yg = dv(T2 * D, "workspace: yg");
        ids = (int*)dv(A2, "workspace: ids");
        pos = (int*)dv(A2, "workspace: pos");
        rows = (int*)dv(A2, "workspace: rows");
        ng = (int*)dv(1, "workspace: ng");
        tiles = (int*)dv(2 + NE + A2 / 8, "workspace: tiles");
        xs = dv(3 * NL * NE, "workspace: expert scales");
        gslot = (int*)dv(NE, "workspace: gslot");
        goff = (int*)dv(NE + 1, "workspace: goff");
        nmiss = (int*)dv(1, "workspace: nmiss");
        md = (Meta*)dv(sizeof(Meta) / 4, "workspace: md");
        if (qfn::dflash)
            df.buffers(dv, l1 == NL);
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
        const size_t head = last ? (LMAX + 2) * (size_t)NV + LMAX * (2 * CCAP + 1) : 0;
        return (T2 * (DR + D * 2 + 3 * TOPK * NL) + head) * 4 + sizeof(Meta) + (4u << 20) + (qfn::dflash ? Df::pinned_bytes(last) : 0);
    }

    void init(Space* vram, Space* sspace, Space* pinned, const Model* share) {
        auto& m = tc.model;
        eps = (float)m.hpf("glm5-next.attention.layer_norm_rms_epsilon");
        leps = (float)m.hpf("glm5-next.attention.layer_norm_epsilon");
        heps = (float)m.hpf("glm5-next.hyper_connection.epsilon");
        iters = (int)m.hpi("glm5-next.hyper_connection.sinkhorn_iterations");
        rscale = (float)m.hpf("glm5-next.expert_weights_scale");
        clamp = (float)m.hpf("glm5-next.swiglu_clamp_exp", 0);
        lb = (float)m.hpf("glm5-next.kda.gate_lower_bound");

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
            lw.wo = w(b + "attn_output.weight");
            lw.mix_edit = tc.edit(l, "attn");
            lw.sh_edit = tc.edit(l, "shexp");
            if (is_attn(l)) {
                lw.q_a = w(b + "attn_q_a.weight");
                lw.q_norm = w(b + "attn_q_a_norm.weight");
                lw.q_b = w(b + "attn_q_b.weight");
                lw.kv = w(b + "attn_kv_a_mqa.weight");
                lw.kv_norm = w(b + "attn_kv_a_norm.weight");
                lw.kb = w(b + "attn_k_b.weight");
                lw.vb = w(b + "attn_v_b.weight");
                lw.ik = w(b + "indexer.attn_k.weight");
                lw.ik_norm = w(b + "indexer.k_norm.weight");
                lw.ik_bias = w(b + "indexer.k_norm.bias");
                lw.ig = w(b + "indexer_compressor_gate.weight");
                lw.ape = w(b + "indexer_compressor_ape.weight");
                lw.iq = w(b + "indexer.attn_q_b.weight");
                lw.iproj = w(b + "indexer.proj.weight");
            } else {
                lw.wq = w(b + "attn_q.weight");
                lw.wk = w(b + "attn_k.weight");
                lw.wv = w(b + "attn_v.weight");
                lw.cq = w(b + "ssm_conv1d_q.weight");
                lw.ck = w(b + "ssm_conv1d_k.weight");
                lw.cv = w(b + "ssm_conv1d_v.weight");
                lw.fa = w(b + "ssm_f_a.weight");
                lw.fb = w(b + "ssm_f_b.weight");
                lw.ga = w(b + "ssm_g_a.weight");
                lw.gb = w(b + "ssm_g_b.weight");
                lw.beta = w(b + "ssm_beta.weight");
                lw.A = w(b + "ssm_a");
                lw.dtb = w(b + "ssm_dt.bias");
                lw.onorm = w(b + "ssm_norm.weight");
            }
            if (l < NDENSE) {
                lw.gate = w(b + "ffn_gate.weight");
                lw.up = w(b + "ffn_up.weight");
                lw.down = w(b + "ffn_down.weight");
            } else {
                lw.router = w(b + "ffn_gate_inp.weight");
                lw.bias = w(b + "exp_probs_b.bias");
                lw.sh_gate = w(b + "ffn_gate_shexp.weight");
                lw.sh_up = w(b + "ffn_up_shexp.weight");
                lw.sh_down = w(b + "ffn_down_shexp.weight");
            }
        }

        if (l1 == NL) {
            out_norm = w("output_norm.weight");
            out = w("output.weight");
        }
        if (qfn::dflash)
            df.init(*this, l1 == NL);

        buffers(space_dv(vram));
        if (share)
            share_state(*share);
        else
            state_buffers(space_dv(sspace));

        for (int l = NDENSE; l < NL; l++)   // (llama.cpp's conversion of an NVFP4 checkpoint keeps them beside the weights)
            for (int k = 0; k < 3; k++)
                if (const Tensor* t = m.find("blk." + to_string(l) + (k == 0 ? ".ffn_gate_exps.scale" : k == 1 ? ".ffn_up_exps.scale" : ".ffn_down_exps.scale"))) {
                    hxs.resize((size_t)3 * NL * NE, 1.f);
                    t->read(0, NE * 4, &hxs[((size_t)l * 3 + k) * NE]);
                }
        if (!hxs.empty()) {
            int d0 = 0;
            CK(cudaGetDevice(&d0));
            CK(cudaSetDevice(g->device));
            CK(cudaMemcpy(xs, hxs.data(), hxs.size() * 4, cudaMemcpyHostToDevice));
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
        hxf = hp(T2 * D, "staging: hxf");
        hyr = hp(T2 * D, "staging: hyr");
        if (l1 == NL) {
            hlogits = hp((LMAX + 2) * (size_t)NV, "staging: hlogits");
            hcval = hp(LMAX * CCAP, "staging: sampling candidates");
            hcidx = (int*)hp(LMAX * CCAP, "staging: sampling candidates");
            hccnt = (int*)hp(LMAX, "staging: sampling candidates");
        }
        if (df_on())
            df.staging(hp, l0 == 0);
        const size_t A2 = a2();
        hwts = hp(A2 * NL, "staging: hwts");
        hids = (int*)hp(A2 * NL, "staging: hids");
        hpos = (int*)hp(A2 * NL, "staging: hpos");
        hm = (Meta*)hp(sizeof(Meta) / 4, "staging: hm");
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

    // ---- CUDA graphs: keys layer * 8 + job (0 mixer, 1 route, 2 experts, 3 combine), the head NL * 8 (6: with sampling
    // candidates), DFlash2 NL * 8 + 1 (its context) and + 2 (its pass)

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
        }

        if (l1 == NL && T <= LMAX) {
            run(NL * 8, T, st, [&](cudaStream_t q) { head(T, q); });
            run(NL * 8 + 6, T, st, [&](cudaStream_t q) { head_cand(T, q); });
        }
        if (df_on())
            df.prepare_graphs(*this, T, NL * 8 + 1, st);

        graphs.preparing = false;
    }

    // ---- GPU pieces

    // Y[M][N] = X[M][K] W^T: float weights in a GEMV that splits their long rows (op_gemvf; bf16 at few rows op_gemvb) or, read
    // once, on the tensor cores (op_gemmf: about 20 us at least); quantized ones by fbcu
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
        // the GEMV reads the weights once for every 8 rows: more on the tensor cores, up to 32 in 32-row tiles
        cu_gemm(wt.type, wt.p, wt.ld, act, Y, M, wt.N, wt.K, M <= 8 ? CU_GEMV : M <= 32 ? CU_MMA32 : CU_MMA);
    }

    // y[t][h] = W[h] x[t][h] for the attention's heads: W bf16 [AH][N][K]
    void headmm(const Wt& wt, const float* x, float* y, int N, int K, int T, cudaStream_t st) {
        if (T > 16)
            op_gemmf(wt.p, 2, x, y, T, N, K, AH, st);
        else
            glm_headmm(wt.p, x, (size_t)AH * K, y, AH, N, K, T, st);
    }

    static const float* fp(const Wt& t) { return (const float*)t.p; }

    // layer l's mixer between its hyper-connection read and write
    void mixer(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        if (qfn::dflash)
            df.tap(R, l, T, st);   // the drafter's taps: the mean of the layer input's copies
        gemm(lw.hc_fn[0], R, raw, T, st);
        glm_hc_in(raw, R, fp(lw.hc_scale[0]), fp(lw.hc_base[0]), fp(lw.attn_norm), eps, heps, iters, mixa, x, T, st);
        if (is_attn(l))
            attention(l, T, st);
        else
            kda(l, T, st);
        glm_hc_post(R, y, mixa, T, st);
    }

    void kda(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        const int gi = kda_before(l) - kda_before(l0);   // this stage's KDA layer
        float* tail = ctail + (size_t)gi * 9 * KQ;
        void* Sl = (uint8_t*)S + (size_t)gi * KH * KD * KD * sbytes();
        gemm(lw.wq, x, kq, T, st);
        gemm(lw.wk, x, kk, T, st, &lw.wq);
        gemm(lw.wv, x, kvv, T, st, &lw.wk);
        gemm(lw.fa, x, kr, T, st);
        gemm(lw.fb, kr, kf, T, st);
        gemm(lw.beta, x, kbt, T, st);
        op_conv_silu(kq, tail, sC, fp(lw.cq), T, KQ, md, st);
        op_conv_silu(kk, tail + 3 * KQ, sC, fp(lw.ck), T, KQ, md, st);
        op_conv_silu(kvv, tail + 6 * KQ, sC, fp(lw.cv), T, KQ, md, st);
        op_l2heads(kq, T, KQ, KH, KD, st);
        op_l2heads(kk, T, KQ, KH, KD, st);
        glm_kda(kq, kk, kvv, kf, kbt, fp(lw.A), fp(lw.dtb), lb, Sl, sfmt, sS, ky, T, md, st);
        gemm(lw.ga, x, kr, T, st);
        gemm(lw.gb, kr, kg, T, st);
        op_rms_gate(ky, KD, ky, KD, fp(lw.onorm), T * KH, KD, eps, kg, st);
        gemm(lw.wo, ky, y, T, st);
        op_edit(y, D, lw.mix_edit, T, D, st);
    }

    void* pages(int l) const { return (uint8_t*)kvp + (size_t)(attn_before(l) - attn_before(l0)) * npage * GLM_PAGE * kv_bytes(kvt); }

    void attention(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        void* pg = pages(l);
        gemm(lw.q_a, x, qr, T, st);
        op_rms(qr, QR, qr, QR, fp(lw.q_norm), 1, T, QR, eps, st);
        gemm(lw.q_b, qr, q, T, st);
        headmm(lw.kb, q, qa, AD, AQ, T, st);
        gemm(lw.kv, x, lat, T, st);
        op_rms(lat, AD, lat, AD, fp(lw.kv_norm), 1, T, AD, eps, st);
        gemm(lw.ik, x, ikb, T, st);
        glm_layernorm(ikb, fp(lw.ik_norm), fp(lw.ik_bias), ikb, T, ID, leps, st);
        gemm(lw.ig, x, igb, T, st);
        glm_kv_put(lat, ikb, igb, pg, kvt, T, md, st);
        glm_pool(pg, kvt, fp(lw.ape), T, md, st);

        // the indexer's picks of the queries past 512 pools
        gemm(lw.iq, qr, iq, T, st);
        gemm(lw.iproj, x, iw, T, st);
        const int cap = CTX / POOL;
        for (int t0 = 0; t0 < T; t0 += QC) {
            const int nq = std::min(QC, T - t0);
            glm_idx_score(iq, iw, pg, kvt, isc, cap, t0, nq, md, st);
            glm_idx_top(isc, cap, sel, t0, nq, md, st);
        }

        glm_attn(qa, pg, sel, kvt, o, part, T, md, st);
        headmm(lw.vb, o, ov, AQ, AD, T, st);
        gemm(lw.wo, ov, y, T, st);
        op_edit(y, D, lw.mix_edit, T, D, st);
    }

    // layer l's FFN up to the experts: its coefficients, its input, routing and the shared expert (a dense layer: its FFN)
    void route(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        gemm(lw.hc_fn[1], R, raw, T, st);
        glm_hc_in(raw, R, fp(lw.hc_scale[1]), fp(lw.hc_base[1]), fp(lw.ffn_norm), eps, heps, iters, mixf, xf, T, st);
        if (l < NDENSE) {
            gemm(lw.gate, xf, hg, T, st);
            gemm(lw.up, xf, hu, T, st, &lw.gate);
            glm_swiglu(hg, hu, (size_t)T * DFF, clamp, st);
            gemm(lw.down, hg, ys, T, st);
            op_edit(ys, D, lw.sh_edit, T, D, st);
            return;
        }

        gemm(lw.router, xf, lg, T, st);
        glm_route(lg, fp(lw.bias), rscale, T, ids, wts, xc->L[l].dslot, ng, gslot, goff, rows, pos, nmiss, st);
        gemm(lw.sh_gate, xf, hg, T, st);
        gemm(lw.sh_up, xf, hu, T, st, &lw.sh_gate);
        glm_swiglu(hg, hu, (size_t)T * FF, clamp, st);
        gemm(lw.sh_down, hg, ys, T, st);
        op_edit(ys, D, lw.sh_edit, T, D, st);
    }

    void moe(int l, int T, cudaStream_t st) {
        const XCache::Layer& xl = xc->L[l];
        const int A = T * TOPK, gmax = std::min({ A, (int)xl.ex.size(), NE });
        const uint8_t* wd = xl.slab + 2 * FF * xl.ldg;
        const bool mma = T >= MMA_T;   // many rows an expert: each expert's weights read once, on the tensor cores
        cu_quant(xl.tg, xf, T, D, act, mma ? CU_GROUPED : CU_AUTO);
        if (mma) {
            cu_mma_tiles(xl.tg, D, ng, goff, gmax, tiles);
            cu_mma_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, tiles, gslot, goff, rows, gmax, A, act, gu, 2 * FF, D);
        } else {
            cu_gemv_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, act, gu, 2 * FF, D);
        }
        glm_swiglu_rows(gu, hh, A, clamp, hxs.empty() ? nullptr : xs + (size_t)l * 3 * NE, ids, pos, st);
        cu_quant(xl.td, hh, A, FF, act, mma ? CU_GROUPED : CU_AUTO);
        if (mma && cu_fp4(xl.td, FF) != cu_fp4(xl.tg, D))
            cu_mma_tiles(xl.td, FF, ng, goff, gmax, tiles);
        if (mma)
            cu_mma_grouped(xl.td, wd, xl.ldd, xl.bytes, tiles, gslot, goff, nullptr, gmax, A, act, yd, D, FF);
        else
            cu_gemv_grouped(xl.td, wd, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, act, yd, D, FF);
        glm_moe_gather(yd, pos, wts, yg, T, st);
    }

    void combine(int l, int T, cudaStream_t st) {
        if (l < NDENSE)
            glm_hc_post(R, ys, mixf, T, st);
        else
            glm_combine(R, mixf, !xc->L[l].ex.empty() ? yg : nullptr, hyr, nmiss, ys, T, st);
        // FB_GLM_DUMP=<prefix> (with --graphs 0): the residual after layer l of this stage's n-th step into <prefix>.<n>.<l>.f32
        static const char* dump = getenv("FB_GLM_DUMP");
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
        op_gather_rows(R, DR, nlog, Rg, md, st);
        glm_hc_mean(Rg, fp(out_norm), xh, eps, nlog, st);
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

    // the step's token rows t0 .. t1 - 1 into hR (every copy)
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
        }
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

    const uint8_t* bundle(Moe& mo, int l, int ui) {
        if (xc->full)
            return xc->preloaded(l, mo.used[ui]);
        return mo.w[ui]->data();
    }

    // layer l's routing of T tokens (from the GPU): the misses' rows by expert
    void routing(Moe& mo, int l, int T, int workers, bool tail) {
        const int* rid = hids + l * a2();
        const int* rpos = hpos + l * a2();
        const float* rwts = hwts + l * a2();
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
            memset(hyr, 0, (size_t)T * D * 4);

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

        // few misses: each expert's rows in chunks over the workers, up to 16 (whole panels of 64 columns each)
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

    void expert_gu(int l, Moe& mo, int item) {
        const auto& xl = xc->L[l];
        const int ui = item / mo.C;
        const int r0 = span(FF, mo.C, item % mo.C), n = span(FF, mo.C, item % mo.C + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(mo, l, ui);
        const float* sc = hxs.empty() ? nullptr : &hxs[(size_t)l * 3 * NE + mo.used[ui]];
        const float sg = sc ? sc[0] : 1, su = sc ? sc[NE] : 1, sd = sc ? sc[2 * NE] : 1;
        vector<float> gate((size_t)M * n), up((size_t)M * n);
        cpu_gemm(xl.tg, b + r0 * xl.ldg, xl.ldg, mo.xe[ui], M, D, gate.data(), n);
        cpu_gemm(xl.tg, b + (FF + r0) * xl.ldg, xl.ldg, mo.xe[ui], M, D, up.data(), n);
        for (int i = 0; i < M; i++) {
            float* h = mo.h[ui] + (size_t)i * FF + r0;
            const float *gr = gate.data() + (size_t)i * n, *ur = up.data() + (size_t)i * n;
            for (int k = 0; k < n; k++) {
                const float gv = std::min(sg * gr[k], clamp), uv = std::clamp(su * ur[k], -clamp, clamp);
                h[k] = sd * qfn::silu(gv) * uv;
            }
        }
    }

    void expert_down(int l, Moe& mo, int item) {
        const auto& xl = xc->L[l];
        const int ui = item / mo.C;
        const int r0 = span(D, mo.C, item % mo.C), n = span(D, mo.C, item % mo.C + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(mo, l, ui);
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

    // ---- snapshots (rt/kvstore.h), in layer order so they restore under any split: a slot's KDA states and conv tails
    // (its current buffer) and, drafting, its DFlash2 context ring; a page's rows of each attention layer, whole

    template <class Stages> static size_t snap_state(Stages& st0, int slot, int sbuf, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t sb = st0[0]->sbytes(), lS = (size_t)KH * KD * KD * sb, lC = (size_t)9 * KQ * 4;
        const size_t oC = NKDA * lS, oF = oC + NKDA * lC, rb = qfn::dflash ? Df::RB : 0;
        for (auto* m : st0) {
            if (!ps)
                continue;
            const int dev = m->g->device, k0 = kda_before(m->l0);
            const size_t b = sbuf_first(slot, m->n2, m->nc(), m->nbuf) + sbuf % sbuf_count(slot, m->n2, m->nc(), m->nbuf);
            if (m->sS) {
                ps->push_back({ dev, (uint8_t*)m->S + b * m->sS * sb, m->sS * sb, h + k0 * lS });
                ps->push_back({ dev, (uint8_t*)(m->ctail + b * m->sC), m->sC * 4, h + oC + k0 * lC });
            }
            if (m->df.ring && slot < m->n2)
                ps->push_back({ dev, (uint8_t*)m->df.ring + slot * rb, rb, h + oF });
        }

        return oF + rb;
    }

    template <class Stages> static size_t snap_page(Stages& st0, int page, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t n = GLM_PAGE * kv_bytes(st0[0]->kvt);
        for (auto* m : st0)
            if (ps)
                for (int i = 0; i < m->natt(); i++)
                    ps->push_back({ m->g->device, (uint8_t*)m->kvp + ((size_t)i * m->npage + page) * n, n,
                                    h + (attn_before(m->l0) + i) * n });
        return NATT * n;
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

    // the CPU experts of layer l, as dsf::Pipe::cpu_experts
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
                        const int first = Model::chunk_of(D, mo->C, c * (D / Model::RC));
                        const int lastc = Model::chunk_of(D, mo->C, (c + 1) * (D / Model::RC) - 1);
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

    // One step of this wave, as qfn::Pipe::plan's (CPU expert policy); with mtp, the DFlash2 drafts of its sampled
    // segments
    Step* plan(shared_ptr<vector<Seg>> segs, uint32_t id, bool mtp = true, shared_ptr<Chain> after = {}, shared_ptr<Chain> sig = {}) {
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

        if (sig) {   // no n-gram history, no MTP pass: nothing waits on them
            sig->signal(NL);
            sig->signal(NL + 2);
        }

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
        vector<Job*> fups;   // the DFlash2 taps of earlier stages, uploaded to the last
        for (int l = 0; l < NL; l++) {
            Model* m = &at(l);

            // stage boundary: the residual through this stage's pinned staging; bf16 is packed into the sending stage's
            // o scratch and unpacked from the receiving stage's
            if (l == m->l0 && l > 0) {
                Model* src = &at(l - 1);
                if (m->df_on())
                    Model::Df::carry(s, *this, l, T, prev, fups);
                const int rf = residual;
                const size_t rb = (size_t)T * DR * (rf ? 2 : 4);
                float* sbuf = src->kq ? src->kq : src->o;   // scratch of T DR halves
                float* dbuf = m->kq ? m->kq : m->o;
                if (rf) {
                    Job* pack = gpu(*src, K_COPY, l, [src, sbuf, T](cudaStream_t q) { op_to_half(src->R, (uint16_t*)sbuf, (size_t)T * DR, true, q); });
                    pack->what = C_RESIDUAL;
                    edge(prev, pack);
                    prev = pack;
                }

                Job* down = copy(*src, C_RESIDUAL, l, 2, m->hR, rf ? (const void*)sbuf : src->R, rb);
                edge(prev, down);
                Job* up = copy(*m, C_RESIDUAL, l, 1, rf ? (void*)dbuf : m->R, m->hR, rb);
                edge(down, up);
                prev = up;
                if (rf) {
                    Job* unpack = gpu(*m, K_COPY, l, [m, dbuf, T](cudaStream_t q) { op_from_half((const uint16_t*)dbuf, m->R, (size_t)T * DR, true, q); });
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

            Job* mix = gpu(*m, K_QSA, l, [m, l, T](cudaStream_t q) { m->run(l * 8, T, q, [=](cudaStream_t sq) { m->mixer(l, T, sq); }); });
            enter(m, mix);
            edge(prev, mix);
            chained(mix, l);
            Job* rt = gpu(*m, K_ROUTE, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 1, T, q, [=](cudaStream_t sq) { m->route(l, T, sq); }); });
            edge(mix, rt);

            Job* cpu_sum = nullptr;
            Job* gx = nullptr;
            if (l >= NDENSE) {
                if (last_routing && last_routing->lane == rt->lane)
                    edge(last_routing, rt);
                if ((int)m->xc->L[l].ex.size() == NE) {
                    m->xc->n_hit += T * TOPK;
                    m->xc->n_all += T * TOPK;
                } else {
                    Job* to_cpu = add_job(s, m->g, K_COPY, l, 2);
                    to_cpu->what = C_TO_CPU;
                    to_cpu->gpu = [m, l, T](Job&, void* st) {
                        const size_t A = (size_t)T * TOPK, o = l * Model::a2();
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
                    cpu_sum = cpu_experts(s, m, mo, l, T, to_cpu, [=] { m->routing(*mo, l, T, nw, m->xc->tail && !s->prefill); });
                }

                if (!m->xc->L[l].ex.empty()) {
                    gx = gpu(*m, K_EXPERTS, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 2, T, q, [=](cudaStream_t sq) { m->moe(l, T, sq); }); });
                    edge(rt, gx);
                }
            }

            Job* cb = gpu(*m, K_COMBINE, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 3, T, q, [=](cudaStream_t sq) { m->combine(l, T, sq); }); });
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

        Job* seed = nullptr;   // the DFlash2 drafter's context, behind the head
        auto df_seed = [&](Job* after) {
            if (h->df_on())
                seed = Model::Df::seed_job(s, h, stages[0]->cpu, tok, T, NL * 8 + 1, after, fups);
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

            if (g.draft >= 0) {   // speculative: each row sampled as usual, a draft kept only if it comes out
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

        if (h->df_on() && mtp)
            Model::Df::draft_jobs(s, h, stages[0]->cpu, segs, NL * 8 + 1, smp, seed);
        return s;
    }
};

}   // namespace glm
