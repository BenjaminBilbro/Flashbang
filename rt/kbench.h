#pragma once
// --mode kbench (TUNING.md): GPU ops (and the CPU expert GEMM) one at a time over the real weights of the first layers
// of stage 0 (the lm head on the last stage), on random activations. Direct launches let Nsight Compute see every kernel.
#include "../src/std.h"
#include "qfn.h"
#include <algorithm>
#include <random>
#include <sstream>

struct KbenchArgs {
    string ops = "all";              // op names, comma separated (all, or list)
    string json;                     // append each result to this file as a JSON line
    vector<int> T = { 1, 8, 256 };   // token counts
    int reps = 20;                   // timed runs per op and T
    int graph = 0;                   // time reps runs in one CUDA graph
    int cold = 0;                    // with graph: evict L2 before each run (weights from DRAM, as the engine's layers)
    int pos = 2048;                  // the attention's positions end here
};

template <class S> int kbench(vector<qfn::PipeT<S>>& pipes, const KbenchArgs& ka) {
    using namespace qfn;
    using Model = ModelT<S>;
    constexpr int D = S::D, NB = S::NB, DR = S::DR, HR = S::HR, NE = S::NE, TOPK = S::TOPK, FF = S::FF, QKV = S::QKV;
    constexpr int GV = S::GV, GD = S::GD, AH = S::AH, AKV = S::AKV, AD = S::AD, NV = S::NV;
    Model* m = pipes[0].stages[0];                       // the first stage: every op but the head
    Model* h = pipes[0].stages.back();                   // the last stage: the lm head
    const int lg = m->l0 % 4 == 3 ? m->l0 + 1 : m->l0;   // its first GDN layer
    const int la = m->l0 / 4 * 4 + 3;                    // its first attention layer
    const int gi = Model::gdn_before(lg) - Model::gdn_before(m->l0), ai = la / 4 - Model::att_before(m->l0);
    auto &G = m->L[lg], &A = m->L[la];
    const size_t T2 = TMAX + 2;
    std::mt19937 rng(1);

    // random activations, state and KV cache
    auto fill = [&](Model* on, void* p, size_t n, float sc) {
        vector<float> v(n);
        std::normal_distribution<float> nd(0, sc);
        for (auto& x : v)
            x = nd(rng);
        CK(cudaSetDevice(on->g->device));
        CK(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice));
    };

    for (auto [p, n] : { pair<float*, size_t>{ m->R, T2 * DR },
                         { m->Rh, T2 * DR },
                         { m->x, T2 * D },
                         { m->xf, T2 * D },
                         { m->a, T2 * HR },
                         { m->G, T2 * DR },
                         { m->qkvb, T2 * QKV },
                         { m->z, T2 * GV * GD },
                         { m->bb, T2 * GV },
                         { m->aa, T2 * GV },
                         { m->yb, T2 * GV * GD },
                         { m->qg, T2 * AH * AD * 2 },
                         { m->kk, T2 * AKV * AD },
                         { m->vv, T2 * AKV * AD },
                         { m->q, T2 * AH * AD },
                         { m->att, T2 * AH * AD },
                         { m->lg, T2 * NE },
                         { m->hg, T2 * FF },
                         { m->hu, T2 * FF },
                         { m->y, T2 * D },
                         { m->ys, T2 * D },
                         { m->gs, T2 },
                         { m->e, T2 * D },
                         { m->s1, T2 * NB },
                         { m->s2, T2 * NB } })
        fill(m, p, n, 1);
    if (m->sfmt) {   // the state in its 16-bit format, through an f32 copy
        float* t;
        CK(cudaMalloc((void**)&t, m->sS * 4));
        fill(m, t, m->sS, 0.05f);
        op_to_half(t, (uint16_t*)m->S, m->sS, m->sfmt == 2, cudaStreamPerThread);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(t));
    } else {
        fill(m, (float*)m->S, m->sS, 0.05f);
    }

    fill(m, m->ctail, m->sC, 1);
    fill(m, m->Ic, (size_t)(Model::att_before(m->l1) - Model::att_before(m->l0)) * m->npage * IPAGE, 1);
    fill(m, m->qi, T2 * IHEADS * IDIM, 1);
    fill(h, h->x, T2 * D, 1);
    {   // the KV pages: values in +-[0.5, 1), in the cache's format
        const int kb = kv_bytes(m->kvt);
        const size_t n = (size_t)(Model::att_before(m->l1) - Model::att_before(m->l0)) * m->npage * m->sKV;
        vector<uint8_t> kv(n * kb);
        for (size_t i = 0; i < n; i++) {
            const uint32_t r = rng();
            const float f = (r & 1 ? -1.0f : 1.0f) * (0.5f + (r >> 8 & 1023) / 2048.0f);
            const uint16_t f16 = m->kvt == KV_BF16 ? fbm::to_bf16(f) : fbm::f16_from_soft(f);
            if (m->kvt == KV_F32)
                memcpy(&kv[i * 4], &f, 4);
            else if (m->kvt == KV_E4M3)
                kv[i] = (uint8_t)((r & 1) << 7 | 6 << 3 | (r >> 8 & 7));
            else
                memcpy(&kv[i * 2], &f16, 2);
        }

        CK(cudaSetDevice(m->g->device));
        CK(cudaMemcpy(m->Kc, kv.data(), kv.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(m->Vc, kv.data(), kv.size(), cudaMemcpyHostToDevice));
        CK(cudaMemset(m->nmiss, 0, 4));
    }

    // the metadata: one segment in slot 0 (pages 0, 1, ..) at positions pos - T ..
    auto meta = [&](int T) {
        Meta& M = *m->hm;
        meta_init(M);
        M.T = T;
        M.nseg = 1;
        M.nlog = std::min(T, LMAX);
        M.s0[0] = 0;
        M.sn[0] = T;
        M.sslot[0] = 0;
        M.n2 = M.nc = 0;
        M.sbuf[0] = 0;
        M.ckpt[0] = -1;
        for (int t = 0; t < T; t++) {
            M.pos[t] = ka.pos - T + t;
            M.slot[t] = 0;
            M.tseg[t] = 0;
            M.rp[t][0] = M.rp[t][1] = M.rp[t][2] = M.pos[t];
        }

        M.poff[0] = 0;
        M.npages = (CTX + KP - 1) / KP;
        for (int k = 0; k < M.npages; k++)
            M.page[k] = k;
        for (int i = 0; i < M.nlog; i++)
            M.lrow[i] = T - M.nlog + i;
        for (Model* x : { m, h }) {
            CK(cudaSetDevice(x->g->device));
            CK(cudaMemcpy(x->md, &M, meta_bytes(M), cudaMemcpyHostToDevice));
        }
    };

    // the ops: name, stage, run(T, stream), output(T), buffers modified in place (restored before each comparison run),
    // weight bytes read (for GB/s), a CPU op
    using Out = pair<const float*, size_t>;
    using IO = vector<pair<void*, size_t>>;

    struct Op {
        string name;
        Model* on;
        function<void(int, cudaStream_t)> run;
        function<Out(int)> out;
        function<IO(int)> io;
        size_t wbytes = 0;
        bool cpu = false;
    };

    auto wb = [](const Wt& w) { return w.ld * (size_t)w.N; };
    auto none = [](int) { return IO{}; };
    void* Sg = (uint8_t*)m->S + (size_t)gi * GV * GD * GD * m->sbytes();   // the GDN layer's state in slot 0
    const size_t sgb = (size_t)GV * GD * GD * m->sbytes();
    float* tl = m->ctail + (size_t)gi * 3 * QKV;                                      // its conv tail
    void* Kl = (uint8_t*)m->Kc + (size_t)ai * m->npage * m->sKV * kv_bytes(m->kvt);   // the attention layer's KV cache
    void* Vl = (uint8_t*)m->Vc + (size_t)ai * m->npage * m->sKV * kv_bytes(m->kvt);
    float* Il = m->Ic + (size_t)ai * m->npage * IPAGE;   // its indexer's keys
    const Tensor& Wg = m->tc.model.get("blk." + to_string(lg) + ".ffn_gate_exps.weight");
    const auto wg0 = m->xc->full ? fio::BlobLru::Blob{} : m->xc->bundle(lg, 0);
    const auto* wgptr = m->xc->full ? m->xc->preloaded(lg, 0) : wg0->data();
    vector<float> cx(T2 * D), cy(T2 * FF);
    for (auto& v : cx)
        v = std::normal_distribution<float>(0, 1)(rng);
    vector<Op> ops = {
        { "rms", m, [&](int T, cudaStream_t st) { op_rms(m->R, D, m->Rh, D, (const float*)G.attn_hc[0].p, NB, T * NB, D, m->eps, st); },
          [&](int T) {
              return Out{ m->Rh, (size_t)T * DR };
          },
          none },
        { "gr_down", m, [&](int T, cudaStream_t st) { m->gemm(G.attn_hc[1], m->Rh, m->a, T, st); },
          [&](int T) {
              return Out{ m->a, (size_t)T * HR };
          },
          none, wb(G.attn_hc[1]) },
        { "gr_up", m, [&](int T, cudaStream_t st) { m->gemm(G.attn_hc[2], m->a, m->G, T, st); },
          [&](int T) {
              return Out{ m->G, (size_t)T * DR };
          },
          none, wb(G.attn_hc[2]) },
        { "gr_read", m, [&](int T, cudaStream_t st) { m->gr_read(G.attn_hc, m->R, T, m->x, m->s1, st); },
          [&](int T) {
              return Out{ m->x, (size_t)T * D };
          },
          none, wb(G.attn_hc[1]) + wb(G.attn_hc[2]) + wb(G.attn_hc[3]) },
        { "inject", m, [&](int T, cudaStream_t st) { m->gemm(G.attn_hc[3], m->Rh, m->s1, T, st); },
          [&](int T) {
              return Out{ m->s1, (size_t)T * NB };
          },
          none, wb(G.attn_hc[3]) },
        { "beta_alpha", m, [&](int T, cudaStream_t st) { m->gemm2(G.beta, m->bb, G.alpha, m->aa, m->x, T, st); },
          [&](int T) {
              return Out{ m->bb, (size_t)T * GV };
          },
          none, wb(G.beta) + wb(G.alpha) },
        { "qkv", m, [&](int T, cudaStream_t st) { m->gemm(G.qkv, m->x, m->qkvb, T, st); },
          [&](int T) {
              return Out{ m->qkvb, (size_t)T * QKV };
          },
          none, wb(G.qkv) },
        { "conv", m, [&](int T, cudaStream_t st) { op_conv_silu(m->qkvb, tl, m->sC, (const float*)G.conv.p, T, QKV, m->md, st); },
          [&](int T) {
              return Out{ m->qkvb, (size_t)T * QKV };
          },
          [&](int T) {
              return IO{ { m->qkvb, (size_t)T * QKV * 4 }, { tl, (size_t)3 * QKV * 4 } };
          } },
        { "l2heads", m, [&](int T, cudaStream_t st) { op_l2heads(m->qkvb, T, QKV, 32, GD, st); },
          [&](int T) {
              return Out{ m->qkvb, (size_t)T * QKV };
          },
          [&](int T) {
              return IO{ { m->qkvb, (size_t)T * QKV * 4 } };
          } },
        { "gdn", m,
          [&](int T, cudaStream_t st) {
              op_gdn(m->qkvb, m->bb, m->aa, (const float*)G.A.p, (const float*)G.dtb.p, Sg, m->sfmt, m->sS, m->yb, GV, T, m->md, st);
          },
          [&](int T) {
              return Out{ m->yb, (size_t)T * GV * GD };
          },
          [&](int) {
              return IO{ { Sg, sgb } };
          } },
        { "ssm_out", m, [&](int T, cudaStream_t st) { m->gemm(G.ssm_out, m->yb, m->y, T, st); },
          [&](int T) {
              return Out{ m->y, (size_t)T * D };
          },
          none, wb(G.ssm_out) },
        { "mixer_gdn", m, [&](int T, cudaStream_t st) { m->mixer(lg, T, st); },
          [&](int T) {
              return Out{ m->R, (size_t)T * DR };
          },
          [&](int T) {
              return IO{ { m->R, (size_t)T * DR * 4 }, { Sg, sgb }, { tl, (size_t)3 * QKV * 4 } };
          },
          wb(G.qkv) + wb(G.gate) + wb(G.ssm_out) + wb(G.attn_hc[1]) + wb(G.attn_hc[2]) },
        { "rope", m, [&](int T, cudaStream_t st) { op_rope(m->q, T * AH, AD, AH, 64, m->rope_base, m->md, st); },
          [&](int T) {
              return Out{ m->q, (size_t)T * AH * AD };
          },
          [&](int T) {
              return IO{ { m->q, (size_t)T * AH * AD * 4 } };
          } },
        { "kv_append", m, [&](int T, cudaStream_t st) { op_kv_append(m->kk, m->vv, Kl, Vl, m->sKV, m->kvt, AKV, T, m->md, st); },
          [&](int) {
              return Out{ nullptr, 0 };
          },
          none },
        { "attn", m,
          [&](int T, cudaStream_t st) {
              op_attn(m->q, Kl, Vl, m->sKV, m->kvt, AH, AKV, m->qg, m->att, T, 1, CTX, m->md, nullptr, st, m->att_tmp);
          },
          [&](int T) {
              return Out{ m->att, (size_t)T * AH * AD };
          },
          none },
        { "indexer", m,
          [&](int T, cudaStream_t st) {
              m->gemm2(A.iq, m->qi, A.ik, m->ki, m->x, T, st);
              op_rms(m->qi, IDIM, m->qi, IDIM, (const float*)A.iq_norm.p, 1, T * IHEADS, IDIM, m->eps, st);
              op_rope(m->qi, T * IHEADS, IDIM, IHEADS, 64, m->rope_base, m->md, st);
              op_idx_append(m->ki, Il, (const float*)A.ik_norm.p, m->eps, m->rope_base, T, m->md, st);
          },
          [&](int T) {
              return Out{ m->qi, (size_t)T * IHEADS * IDIM };
          },
          none, wb(A.iq) + wb(A.ik) },
        { "idx_select", m, [&](int T, cudaStream_t st) { op_idx_select(m->qi, Il, m->sel, T, 1, CTX, m->md, st, m->idx_scores); },
          [&](int T) {
              return Out{ (const float*)m->sel, (size_t)T * ITOP };
          },
          none },
        { "attn_sel", m,
          [&](int T, cudaStream_t st) {
              op_attn(m->q, Kl, Vl, m->sKV, m->kvt, AH, AKV, m->qg, m->att, T, 1, CTX, m->md, m->sel, st, m->att_tmp, m->idx_scores);
          },
          [&](int T) {
              return Out{ m->att, (size_t)T * AH * AD };
          },
          none },
        { "mixer_attn", m, [&](int T, cudaStream_t st) { m->mixer(la, T, st); },
          [&](int T) {
              return Out{ m->R, (size_t)T * DR };
          },
          [&](int T) {
              return IO{ { m->R, (size_t)T * DR * 4 } };
          },
          wb(A.q) + wb(A.k) + wb(A.v) + wb(A.o) },
        { "router", m, [&](int T, cudaStream_t st) { m->gemm(G.router, m->xf, m->lg, T, st); },
          [&](int T) {
              return Out{ m->lg, (size_t)T * NE };
          },
          none, wb(G.router) },
        { "topk", m, [&](int T, cudaStream_t st) { op_topk<S>(m->lg, T, m->ids, m->wts, st); },
          [&](int T) {
              return Out{ m->wts, (size_t)T * TOPK };
          },
          none },
        { "moe_plan", m,
          [&](int T, cudaStream_t st) {
              op_moe_plan<S>(m->ids, m->xc->L[lg].dslot, T, m->ng, m->gslot, m->goff, m->rows, m->pos, m->nmiss, st);
          },
          [&](int) {
              return Out{ nullptr, 0 };
          },
          none },
        { "experts", m, [&](int T, cudaStream_t st) { m->moe(lg, T, st); },
          [&](int T) {
              return Out{ m->yg, (size_t)T * D };
          },
          none },
        { "shared_expert", m,
          [&](int T, cudaStream_t st) {
              m->gemm(G.sh_gate, m->xf, m->hg, T, st);
              m->gemm(G.sh_up, m->xf, m->hu, T, st);
              op_swiglu(m->hg, m->hu, (size_t)T * FF, st);
              m->gemm(G.sh_down, m->hg, m->ys, T, st);
          },
          [&](int T) {
              return Out{ m->ys, (size_t)T * D };
          },
          none, wb(G.sh_gate) + wb(G.sh_up) + wb(G.sh_down) },
        // combine without CPU work (nmiss = 0), and with it: then it also reads the CPU's sum from host memory (PCIe),
        // in f32
        { "combine", m,
          [&](int T, cudaStream_t st) {
              CK(cudaMemsetAsync(m->nmiss, 0, 4, st));
              op_moe_combine<S>(m->y, m->hyr, 0, m->nmiss, m->yg, m->ys, m->gs, T, st);
          },
          [&](int T) {
              return Out{ m->y, (size_t)T * D };
          },
          none },
        { "combine_cpu", m,
          [&](int T, cudaStream_t st) {
              CK(cudaMemsetAsync(m->nmiss, 1, 4, st));
              op_moe_combine<S>(m->y, m->hyr, 0, m->nmiss, m->yg, m->ys, m->gs, T, st);
          },
          [&](int T) {
              return Out{ m->y, (size_t)T * D };
          },
          none },
        { "combine_cpu16", m,
          [&](int T, cudaStream_t st) {
              CK(cudaMemsetAsync(m->nmiss, 1, 4, st));
              op_moe_combine<S>(m->y, m->hyr, 2, m->nmiss, m->yg, m->ys, m->gs, T, st);
          },
          [&](int T) {
              return Out{ m->y, (size_t)T * D };
          },
          none },
        { "lm_head", h, [&](int T, cudaStream_t st) { h->gemm(h->out, h->x, h->logits, std::min(T, LMAX), st); },
          [&](int T) {
              return Out{ h->logits, (size_t)std::min(T, LMAX) * NV };
          },
          none, wb(h->out) },
        { "cpu_gemm", m, [&](int T, cudaStream_t) { cpu_gemm(Wg.type, wgptr, Wg.nb1(), cx.data(), T, D, cy.data(), FF); },
          [&](int T) {
              return Out{ cy.data(), (size_t)T * FF };
          },
          none, (size_t)FF * Wg.nb1(), true },
    };

    if (ka.ops == "list") {
        for (auto& o : ops)
            printf("%s\n", o.name.c_str());
        return 0;
    }

    vector<string> want;
    std::stringstream ss(ka.ops);
    for (string x; std::getline(ss, x, ',');)
        want.push_back(x);

    FILE* js = ka.json.empty() ? nullptr : fopen(ka.json.c_str(), "a");
    printf("kbench: layer %d (GDN) and %d (attention) on GPU%d, lm head on GPU%d, positions up to %d, %d reps\n", lg, la,
           gpu_no(m->g->device), gpu_no(h->g->device), ka.pos, ka.reps);
    printf("%-14s %4s %11s %11s %9s\n", "op", "T", "us", "us_min", "GB/s");
    std::map<int, void*> flushes;
    const size_t flush_bytes = (size_t)256 << 20;
    for (int T : ka.T) {
        meta(T);
        CK(cudaSetDevice(m->g->device));
        op_topk<S>(m->lg, T, m->ids, m->wts, cudaStreamPerThread);   // consistent routing for the expert ops
        op_moe_plan<S>(m->ids, m->xc->L[lg].dslot, T, m->ng, m->gslot, m->goff, m->rows, m->pos, m->nmiss, cudaStreamPerThread);
        CK(cudaMemset(m->nmiss, 0, 4));
        CK(cudaDeviceSynchronize());
        for (auto& o : ops) {
            if (want[0] != "all" && std::find(want.begin(), want.end(), o.name) == want.end())
                continue;

            CK(cudaSetDevice(o.on->g->device));
            cudaStream_t st = cudaStreamPerThread;
            void*& flush = flushes[o.on->g->device];   // --cold: L2 evictions, a buffer well past any L2
            if (ka.cold && !flush)
                CK(cudaMalloc(&flush, flush_bytes));
            IO io = o.io(T);
            vector<void*> saved;
            for (auto [p, n] : io) {
                void* c;
                CK(cudaMalloc(&c, n));
                CK(cudaMemcpy(c, p, n, cudaMemcpyDeviceToDevice));
                saved.push_back(c);
            }

            // one run from the saved inputs, its output to the host
            auto once = [&](vector<float>& res) {
                for (size_t i = 0; i < io.size(); i++)
                    CK(cudaMemcpy(io[i].first, saved[i], io[i].second, cudaMemcpyDeviceToDevice));
                o.run(T, st);
                CK(cudaStreamSynchronize(st));
                auto [p, n] = o.out(T);
                res.resize(n);
                if (n) {
                    if (o.cpu)
                        memcpy(res.data(), p, n * 4);
                    else
                        CK(cudaMemcpy(res.data(), p, n * 4, cudaMemcpyDeviceToHost));
                }
            };

            // the min and median of reps runs, us
            auto timeit = [&]() {
                vector<double> t;
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0));
                CK(cudaEventCreate(&e1));
                o.run(T, st);
                CK(cudaGetLastError());     // (a launch that failed)
                if (ka.graph && !o.cpu) {   // reps runs in one CUDA graph, as the engine runs decode steps: no launch overhead
                    // a graph of reps runs (each after an L2 eviction when cold, the evictions alone timed too): us per run
                    auto graph_us = [&](bool op, bool evict) {
                        cudaGraph_t g;
                        cudaGraphExec_t ex;
                        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
                        for (int r = 0; r < ka.reps; r++) {
                            if (evict)
                                CK(cudaMemsetAsync(flush, r & 255, flush_bytes, st));
                            if (op)
                                o.run(T, st);
                        }
                        CK(cudaStreamEndCapture(st, &g));
#if CUDART_VERSION >= 12000
                        CK(cudaGraphInstantiate(&ex, g, 0));
#else
                        CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
#endif
                        vector<double> u;
                        for (int r = 0; r < 7; r++) {
                            CK(cudaEventRecord(e0, st));
                            CK(cudaGraphLaunch(ex, st));
                            CK(cudaEventRecord(e1, st));
                            CK(cudaEventSynchronize(e1));
                            float ms;
                            CK(cudaEventElapsedTime(&ms, e0, e1));
                            u.push_back(ms * 1e3 / ka.reps);
                        }

                        CK(cudaGraphExecDestroy(ex));
                        CK(cudaGraphDestroy(g));
                        std::sort(u.begin(), u.end());
                        return u;
                    };

                    t = graph_us(true, ka.cold);
                    if (ka.cold) {   // less the evictions' median
                        const double ev = graph_us(false, true)[3];
                        for (double& x : t)
                            x -= ev;
                    }

                    CK(cudaEventDestroy(e0));
                    CK(cudaEventDestroy(e1));
                    return pair<double, double>{ t[0], t[t.size() / 2] };
                }

                for (int r = 0; r < ka.reps; r++) {
                    if (o.cpu) {
                        const uint64_t a = now_ns();
                        o.run(T, st);
                        t.push_back((now_ns() - a) / 1e3);
                        continue;
                    }

                    CK(cudaEventRecord(e0, st));
                    o.run(T, st);
                    CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    t.push_back(ms * 1e3);
                }

                CK(cudaEventDestroy(e0));
                CK(cudaEventDestroy(e1));
                std::sort(t.begin(), t.end());
                return pair<double, double>{ t[0], t[t.size() / 2] };
            };

            // time the built-in kernels
            vector<float> a;
            nvtxRangePushA(("kb " + o.name).c_str());   // tool/ncu.py profiles the kernels in this range
            once(a);
            const auto [amin, amed] = timeit();
            char gb[32] = "";
            if (o.wbytes)
                snprintf(gb, sizeof(gb), "%.0f", o.wbytes / (amed * 1e3));
            printf("%-14s %4d %11.1f %11.1f %9s\n", o.name.c_str(), T, amed, amin, gb);
            if (js)
                fprintf(js, "{\"op\":\"%s\",\"T\":%d,\"us\":%.2f,\"us_min\":%.2f,\"wbytes\":%zu}\n", o.name.c_str(), T, amed, amin,
                        o.wbytes);
            nvtxRangePop();
            for (void* c : saved)
                CK(cudaFree(c));
        }
    }

    if (js)
        fclose(js);
    return 0;
}
