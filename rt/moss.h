#pragma once
// MOSS-Image (model/moss-image.h), text to image. A flow-matching transformer turns noise into the latents of an image, 16 x 16
// pixels a token, which the FLUX.2 VAE's decoder turns into pixels (rt/dit.h). Its text is Qwen3.5 9B's last hidden states
// over the prompt in its chat template. The forward pass (OpenMOSS's pipeline_moss_image.py):
//   prompt: c = two bidirectional blocks over W_p h + b, h the encoder's last layer, normed
//   a step from noise level t to t': e = time(t); (shift, scale, gate) of the attention and of the MLP = W_m e + b, the
//     same for every block and token. 42 blocks over the image's tokens, then the text's:  y = RMSNorm(x) (1 + scale) + shift,
//     x += gate W_o attention(W_q y, W_k y, W_v y);  x += gate W_down SiTU(W_up y)
//     v = W_out (RMSNorm(x) (1 + scale') + shift') over the image's tokens
//   guidance: v_0 the same over the empty prompt without block 22; x_t' = x_t + (t' - t) (v_0 + 3 (v - v_0)) (a Residual
//     view frame's last half of the steps: v alone)
// With a distillation LoRA in force (one the LoRA list gives steps, rt/lora.h: akhaliq's MOSS-Image-SFT-4-steps, which the
// app downloads with the model) v alone, no guidance, and a Residual view frame takes the LoRA's steps.
// The text encoder's weights stay in pinned host memory; its layers pass through the workspace as they run (as FLUX 3's), over
// the prompt and the empty one together in pieces of MT tokens, with the dense language models' ops (rt/ops.h).
#include "dit.h"
#include "dream.h"
#include "moss_letters.h"
#include <fstream>
#include <sstream>

namespace moss {

using dit::Mat;
using img::Piece;
using img::Task;

struct Model : dit::Model {
    // the transformer
    static constexpr int D = 3072, H = 24, FF = 8192, NL = 42;
    static constexpr int SKIP = 22;         // the block the pass over the empty prompt leaves out
    static constexpr float GUIDE = 3;       // guidance scale
    static constexpr double SHIFT = 5;      // of the noise levels

    // the text encoder, Qwen3.5 9B: GDN layers, attention every 4th
    static constexpr int TD = 4096, TFF = 12288, TL = 32;
    static constexpr int GV = 32, GD = 128, QKV = 8192;   // GDN: v heads, head size, q | k | v
    static constexpr int AH = 16, AKV = 4, AD = 256;      // attention: q heads, kv heads, head size
    static constexpr int PRE = 3, POST = 7;               // the chat template's tokens before the prompt's, after them

    // a piece's size: RM rows of the projections and the MLP, RA queries (rt/dit.h)
    static constexpr int RM = 512;

    fbr::Model dit, enc;
    float eps = 1e-6f, rope_base = 1e7f;   // the encoder's

    struct Block {
        Mat q, k, v, o, up, down;   // up: [up | gate]
        float *n1, *n2, *qn, *kn;
    };

    struct TextBlock {   // the adapter's
        Mat qkv, o, gate, up, down;
        float *bqkv, *bo, *bgate, *bup, *bdown;
        float *n1, *n2, *qn, *kn;
    };

    struct TextLayer {   // offsets into the layer's weights
        Mat qkv, gate, beta, alpha, out;   // GDN
        Mat q, k, v, o;                    // attention
        Mat fgate, fup, fdown;
        float *ln1, *ln2, *conv, *A, *dtb, *sn, *qn, *kn;
        bool attn = false;
        uint8_t* host;   // the weights
        size_t size;
    };

    struct Vec {   // a vector of floats and its device copy
        const fbr::Tensor* t;
        float** p;
    };

    struct TextPart {   // a text layer's tensor: its matrix or vector
        const fbr::Tensor* t;
        Mat* m;
        float** f;
    };

    vector<Block> blocks;
    TextBlock tb[2];
    Mat emb, tproj, time1, time2, smod, hmod, out;
    float *b_emb, *b_tproj, *b_time1, *b_time2, *b_smod, *b_hmod, *fnorm, *onorm;
    vector<Vec> vecs;
    vector<TextLayer> tl;
    vector<vector<TextPart>> tparts;
    size_t slot = 0;   // the largest text layer

    // device state between the phases
    float* ctx;      // [2][max_text][D]: the prompt's rows from the adapter, the empty prompt's
    float* rot[2];   // [tokens + max_text][128]: (cos, sin) of the image's and the text's rotary embedding, a pass each
    float* trot;     // [max_text][128]: the text's alone

    // the workspace of a step
    float *temb, *mod, *head;   // the time's embedding; (shift, scale, gate) of the attention and of the MLP; the output's
    float *X, *Hn, *C, *U, *G, *v0;
    void *Q, *K, *V;   // f16
    CuAct act;

    // the workspace of the prompt: the weights of two layers in turn, the encoder's rows, a piece's, the recurrent state of the
    // two sequences, the KV cache of the layer; then the adapter's
    uint8_t* tw[2];
    float *EX, *EH, *EY, *qkvb, *z, *bb, *aa, *yb, *q, *kk, *vv, *fg, *fu, *gst, *tails, *att_tmp;
    void *Kc, *Vc;
    uint8_t* metas;
    CuAct tact;
    float *AX, *AN, *AQKV, *AC, *AU, *AG;
    void *AQ, *AK, *AV;
    CuAct aact;

    // pinned host memory
    float *h_emb, *h_rot, *h_time;
    uint8_t* h_meta;

    vector<int> last;        // the prompt ctx holds
    int tlen[2] = {};        // the rows of text of each pass
    const float* neg;        // the second pass's: ctx's second half, or one of Residual view's
    int rot_key[4] = {};     // the text lengths and image size rot holds

    // the encoder's rows, the KV pages of a sequence, the pieces of a layer and the bytes of a piece's Meta, at most
    int enc_rows() const { return max_text + PRE + POST; }
    int pages() const { return (max_text + KP - 1) / KP; }
    int chunks() const { return (enc_rows() + MT - 1) / MT + 1; }
    size_t meta_size() const { return (offsetof(Meta, page) + 2 * pages() * sizeof(int) + 255) / 256 * 256; }

    bool load(const string& package, bool direct) override {
        if (!dit.load(package, false, direct) || !enc.load(package + "#encoder.manifest.txt", false, direct) || !load_vae(package, direct))
            return false;

        max_text = 1024;
        eps = (float)enc.hpf("qwen35.attention.layer_norm_rms_epsilon");
        rope_base = (float)enc.hpf("qwen35.rope.freq_base");
        auto mat = [](fbr::Model& m, const string& n) {
            const fbr::Tensor& t = m.get(n);
            return Mat{ &t, nullptr, (int)t.ne[1], (int)t.ne[0] };
        };
        auto vec = [&](fbr::Model& m, const string& n, float*& p) { vecs.push_back({ &m.get(n), &p }); };

        blocks.resize(NL);
        for (int i = 0; i < NL; i++) {
            const string n = "layers." + to_string(i) + ".";
            Block& b = blocks[i];
            b.q = mat(dit, n + "proj.q.weight");
            b.k = mat(dit, n + "proj.k.weight");
            b.v = mat(dit, n + "proj.v.weight");
            b.o = mat(dit, n + "proj.o.weight");
            b.up = mat(dit, n + "proj.ffn_up_gate.weight");
            b.down = mat(dit, n + "proj.ffn_down.weight");
            vec(dit, n + "norm1.weight", b.n1);
            vec(dit, n + "norm2.weight", b.n2);
            vec(dit, n + "q_norm.weight", b.qn);
            vec(dit, n + "k_norm.weight", b.kn);
        }

        for (int i = 0; i < 2; i++) {
            const string n = "text_embedder.blocks." + to_string(i) + ".";
            TextBlock& b = tb[i];
            b.qkv = mat(dit, n + "qkv.weight");
            b.o = mat(dit, n + "proj.weight");
            b.gate = mat(dit, n + "ffn_gate.weight");
            b.up = mat(dit, n + "ffn_up.weight");
            b.down = mat(dit, n + "ffn_down.weight");
            vec(dit, n + "qkv.bias", b.bqkv);
            vec(dit, n + "proj.bias", b.bo);
            vec(dit, n + "ffn_gate.bias", b.bgate);
            vec(dit, n + "ffn_up.bias", b.bup);
            vec(dit, n + "ffn_down.bias", b.bdown);
            vec(dit, n + "norm1.weight", b.n1);
            vec(dit, n + "norm2.weight", b.n2);
            vec(dit, n + "q_norm.weight", b.qn);
            vec(dit, n + "k_norm.weight", b.kn);
        }

        emb = mat(dit, "video_embedder.weight");
        tproj = mat(dit, "text_embedder.proj.weight");
        time1 = mat(dit, "time_embedding.0.weight");
        time2 = mat(dit, "time_embedding.2.weight");
        smod = mat(dit, "shared_block_modulation.weight");
        hmod = mat(dit, "video_head_modulation.weight");
        out = mat(dit, "final_linear_video.weight");
        vec(dit, "video_embedder.bias", b_emb);
        vec(dit, "text_embedder.proj.bias", b_tproj);
        vec(dit, "time_embedding.0.bias", b_time1);
        vec(dit, "time_embedding.2.bias", b_time2);
        vec(dit, "shared_block_modulation.bias", b_smod);
        vec(dit, "video_head_modulation.bias", b_hmod);
        vec(dit, "final_norm_video.weight", fnorm);
        vec(enc, "output_norm.weight", onorm);

        tl.resize(TL);
        tparts.resize(TL);
        for (int l = 0; l < TL; l++) {
            const string b = "blk." + to_string(l) + ".";
            TextLayer& y = tl[l];
            vector<TextPart>& p = tparts[l];
            auto m = [&](Mat& x, const char* n) {
                x = mat(enc, b + n);
                p.push_back({ x.t, &x, nullptr });
            };
            auto f = [&](float*& x, const char* n) { p.push_back({ &enc.get(b + n), nullptr, &x }); };

            y.attn = enc.find(b + "attn_q.weight");
            if (y.attn) {
                m(y.q, "attn_q.weight");
                m(y.k, "attn_k.weight");
                m(y.v, "attn_v.weight");
                m(y.o, "attn_output.weight");
                f(y.qn, "attn_q_norm.weight");
                f(y.kn, "attn_k_norm.weight");
            } else {
                m(y.qkv, "attn_qkv.weight");
                m(y.gate, "attn_gate.weight");
                m(y.beta, "ssm_beta.weight");
                m(y.alpha, "ssm_alpha.weight");
                m(y.out, "ssm_out.weight");
                f(y.conv, "ssm_conv1d.weight");
                f(y.A, "ssm_a");
                f(y.dtb, "ssm_dt.bias");
                f(y.sn, "ssm_norm.weight");
            }
            m(y.fgate, "ffn_gate.weight");
            m(y.fup, "ffn_up.weight");
            m(y.fdown, "ffn_down.weight");
            f(y.ln1, "attn_norm.weight");
            f(y.ln2, "post_attention_norm.weight");
        }

        return true;
    }

    vector<Mat*> mats() override {
        vector<Mat*> r{ &emb, &tproj, &time1, &time2, &smod, &hmod, &out };
        for (TextBlock& b : tb)
            for (Mat* m : { &b.qkv, &b.o, &b.gate, &b.up, &b.down })
                r.push_back(m);
        for (Block& b : blocks)
            for (Mat* m : { &b.q, &b.k, &b.v, &b.o, &b.up, &b.down })
                r.push_back(m);
        return r;
    }

    void lora_prompt() override {   // the adapter's LoRAs change the prompt's rows
        bool a = tproj.R;
        for (TextBlock& b : tb)
            for (Mat* m : { &b.qkv, &b.o, &b.gate, &b.up, &b.down })
                a |= m->R > 0;
        if (a)
            last.clear();
    }

    // every device buffer from dv(bytes, label)
    template <class F> void buffers(F dv) {
        for (Mat* m : mats())
            m->p = dv(m->t->size + 16, "image weights");
        for (Vec& v : vecs)
            *v.p = (float*)dv(v.t->size + 16, "image weights");
        vae_buffers(dv);

        const size_t nt = max_text, n = nt + tokens(), ne = enc_rows();
        ctx = (float*)dv(2 * nt * D * 4, "image workspace");
        for (float*& r : rot)
            r = (float*)dv(n * 512, "image workspace");
        trot = (float*)dv(nt * 512, "image workspace");

        // the workspace: its three layouts from base, and the bytes of the largest; the LoRAs after the first two
        auto layouts = [&](uint8_t* base) {
            size_t used = 0, top = 0;
            auto d = [&](size_t c) {
                uint8_t* p = base + used;
                used += (c + 255) / 256 * 256;
                top = std::max(top, used);
                return p;
            };
            auto f = [&](size_t c) { return (float*)d(c * 4); };

            temb = f(256 + 2 * D);
            mod = f(6 * D);
            head = f(2 * D);
            X = f(n * D);
            Q = d(n * D * 2);
            K = d(n * D * 2);
            V = d(n * D * 2);
            Hn = f((size_t)RA * D);
            C = f((size_t)RA * D);
            U = f((size_t)RM * 2 * FF);
            G = f((size_t)RM * FF);
            v0 = f((size_t)tokens() * CH);
            act = acts(d, RM, FF);

            used = 0;
            for (int i = 0; i < 2; i++)
                tw[i] = d(slot);
            EX = f(ne * TD);
            EH = f(MT * TD);
            EY = f(MT * TD);
            qkvb = f(MT * QKV);
            z = f(MT * TD);
            bb = f(MT * GV);
            aa = f(MT * GV);
            yb = f(MT * TD);
            q = f(MT * TD);
            kk = f(MT * AKV * AD);
            vv = f(MT * AKV * AD);
            fg = f(MT * TFF);
            fu = f(MT * TFF);
            gst = f(2 * GV * GD * GD);
            tails = f(2 * 3 * QKV);
            att_tmp = f((size_t)(MT + 2) * 8 * AH * (AD + 2));
            Kc = d((size_t)2 * pages() * KP * AKV * AD * 2);
            Vc = d((size_t)2 * pages() * KP * AKV * AD * 2);
            metas = d(chunks() * meta_size());
            tact = acts(d, MT, TFF);
            AX = f(ne * D);
            AN = f(ne * D);
            AQKV = f(ne * 3 * D);
            AC = f(ne * D);
            AQ = d(ne * D * 2);
            AK = d(ne * D * 2);
            AV = d(ne * D * 2);
            AU = f(ne * 2 * FF);
            AG = f(ne * FF);
            aact = acts(d, (int)ne, FF);

            vae_layout(d, used, top, base);
            return top;
        };

        ws = dv(layouts(nullptr), "image workspace");
        layouts(ws);
    }

    size_t bytes() override {
        text_layout(nullptr);
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c + 255) / 256 * 256;
            return (uint8_t*)nullptr;
        });

        return n + (1u << 20);
    }

    // the text layers' weights one after the other from host, each tensor at its offset in its layer; all their bytes
    size_t text_layout(uint8_t* host) {
        size_t at = 0;
        slot = 0;
        for (int l = 0; l < TL; l++) {
            size_t o = 0;
            for (const TextPart& p : tparts[l]) {
                if (p.m)
                    p.m->p = (uint8_t*)o;
                else
                    *p.f = (float*)o;
                o += (p.t->size + 16 + 255) / 256 * 256;
            }

            tl[l].host = host + at;
            tl[l].size = o;
            at += o;
            slot = std::max(slot, o);
        }

        return at;
    }

    template <class F> void host_buffers(F dv) {
        h_emb = (float*)dv((size_t)enc_rows() * TD * 4);
        h_rot = (float*)dv(2 * (size_t)(max_text + tokens()) * 512);
        h_time = (float*)dv(256 * 4);
        h_meta = dv(chunks() * meta_size());
        vae_host(dv);
    }

    size_t host_bytes() override {
        size_t n = text_layout(nullptr);
        host_buffers([&](size_t c) {
            n += (c + 255) / 256 * 256;
            return (uint8_t*)nullptr;
        });

        return n + (1u << 20);
    }

    // the angles of the rotary embedding's 64 pairs at a position (r, f, h, w): 16 of each, base 10000
    static void turn(const float at[4], float* r) {
        for (int j = 0; j < 64; j++) {
            const float a = at[j / 16] * (float)(1 / std::pow(10000.0, (j % 16) / 16.0));
            r[2 * j] = (float)std::cos(a);
            r[2 * j + 1] = (float)std::sin(a);
        }
    }

    void place(Space* gpu, Space* host) override {
        heap::Scope scope(heap::Vision);
        auto take = [](Space* s, size_t n, const char* l) {
            uint8_t* p = s->alloc(n, l);
            if (!p) {
                fprintf(stderr, "%s: out of space for %s\n", s->name.c_str(), l);
                exit(1);
            }

            return p;
        };

        text_layout(take(host, text_layout(nullptr), "text encoder"));
        host_buffers([&](size_t n) { return take(host, n, "image staging"); });
        buffers([&](size_t n, const char* l) { return take(gpu, n, l); });

        CK(cudaSetDevice(dev));
        auto up = [&](void* dst, const void* src, size_t n) { CK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); };
        auto upt = [&](void* dst, const fbr::Tensor& t) {
            const auto b = read(t);
            up(dst, b.data(), b.size());
        };

        for (Mat* m : mats())
            upt(m->p, *m->t);
        for (Vec& v : vecs)
            upt(*v.p, *v.t);

        vector<float> tr((size_t)max_text * 128);   // the text's positions: (0, i, 0, 0)
        for (int i = 0; i < max_text; i++) {
            const float at[4] = { 0, (float)i, 0, 0 };
            turn(at, tr.data() + (size_t)i * 128);
        }
        up(trot, tr.data(), tr.size() * 4);

        enc.load_host("token_embd.weight");
        for (int l = 0; l < TL; l++)
            for (const TextPart& p : tparts[l])
                read(*p.t, tl[l].host + (p.m ? (size_t)p.m->p : (size_t)*p.f));
        place_vae();
    }

    // ---- an image

    static int image_rows(const Task& t) { return t.w / 16 * (t.h / 16); }
    static int empty_rows(const Task& t) { return std::min(PRE + POST, (int)t.prompt.size()); }   // the empty prompt's

    // the noise level before step i, from 1 (or that of t.from) to 0: evenly apart before the shift, then the nearest of the
    // 1000 the model learned (multiples of 1 / 1000)
    static float sigma(const Task& t, int i) {
        if (i >= t.steps)
            return 0;

        const double lo = SHIFT / (1000 + SHIFT - 1), v = t.steps > 1 ? t.from - (t.from - lo) * i / (t.steps - 1) : t.from;
        const double s = SHIFT * v / (1 + (SHIFT - 1) * v);
        return (float)(std::clamp(std::round(s * 1000), 1.0, 1000.0) / 1000);
    }

    int phases(const Task& t) override { return t.steps + 1; }

    vector<Piece> plan(Task& t) override {
        vector<Piece> r;
        pic = false;
        lora_copy(r);

        if (t.phase == 0) {
            tlen[0] = (int)t.prompt.size();
            tlen[1] = empty_rows(t);
            neg = ctx + (size_t)max_text * D;
            start(t, r);
            if (last != t.prompt)
                prompt(t, r);
            return r;
        }

        step(t, t.phase - 1, r);
        if (t.phase == t.steps || preview(t, t.phase)) {
            decode(image_rows(t), t.w, t.h, sigma(t, t.phase), r);
            pic = true;
            lora_up = false;
        }

        return r;
    }

    // the latents' noise, and the rotary embedding
    void start(const Task& t, vector<Piece>& r) {
        const int I = image_rows(t);
        noise(t, I * CH);
        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) { CK(cudaMemcpyAsync(lat, h_lat, (size_t)I * CH * 4, cudaMemcpyHostToDevice, st)); } });
        turn_rows(t, r);
    }

    // the tokens' rotary embedding, each pass's: the image's at (0, text tokens, row, column) about its middle, then the text's
    // at (0, i, 0, 0)
    void turn_rows(const Task& t, vector<Piece>& r) {
        const int I = image_rows(t), pw = t.w / 16, ph = t.h / 16, T[2] = { tlen[0], tlen[1] };
        const size_t stride = (size_t)(max_text + tokens()) * 128;
        if (rot_key[0] == T[0] && rot_key[1] == T[1] && rot_key[2] == t.w && rot_key[3] == t.h)
            return;

        rot_key[0] = T[0];
        rot_key[1] = T[1];
        rot_key[2] = t.w;
        rot_key[3] = t.h;
        for (int s = 0; s < 2; s++)
            for (int i = 0; i < I + T[s]; i++) {
                const bool text = i >= I;
                const float at[4] = { 0, text ? (float)(i - I) : (float)T[s], text ? 0 : i / pw - (ph - 1) * 0.5f,
                                      text ? 0 : i % pw - (pw - 1) * 0.5f };
                turn(at, h_rot + s * stride + (size_t)i * 128);
            }

        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
            for (int s = 0; s < 2; s++)
                CK(cudaMemcpyAsync(rot[s], h_rot + s * stride, (size_t)(I + T[s]) * 512, cudaMemcpyHostToDevice, st));
        } });
    }

    // rows a .. b - 1 of the encoder's, a sequence's n0 and then another's: their Meta (rt/ops.h), a segment and a slot a
    // sequence; its segments
    int meta(Meta& m, int a, int b, int n0) {
        m.T = b - a;
        m.nseg = m.nlog = m.n2 = m.nc = 0;
        m.nb = 2;
        m.rope_factor = 1;
        m.rope_original = 1 << 20;
        m.npages = 0;
        for (int i = a; i < b; i++) {
            const int k = i >= n0, p = i - (k ? n0 : 0), t = i - a;
            if (i == a || i == n0) {
                const int s = m.nseg++;
                m.s0[s] = t;
                m.sn[s] = 0;
                m.sslot[s] = k;
                m.sbuf[s] = 0;
                m.ckpt[s] = -1;
                m.lrow[s] = 0;
                m.poff[s] = m.npages;
                for (int j = 0; j < pages(); j++)
                    m.page[m.npages++] = k * pages() + j;
            }

            const int s = m.nseg - 1;
            m.sn[s]++;
            m.pos[t] = p;
            m.slot[t] = k;
            m.tseg[t] = s;
            m.rp[t][0] = m.rp[t][1] = m.rp[t][2] = p;
        }

        return m.nseg;
    }

    // the prompt and the empty one (its template's tokens) through the encoder and the adapter, into ctx
    void prompt(const Task& t, vector<Piece>& r) {
        last = t.prompt;
        const int n1 = empty_rows(t), pre = std::min(PRE, n1);
        vector<int> e(t.prompt.begin(), t.prompt.begin() + pre);
        e.insert(e.end(), t.prompt.end() - (n1 - pre), t.prompt.end());
        encode(t.prompt, e, r);
        adapt((int)t.prompt.size(), n1, r);
    }

    // sequences a and b (up to enc_rows() tokens together) through the text encoder into EX, before its last norm
    void encode(const vector<int>& a, const vector<int>& b, vector<Piece>& r) {
        vector<int> ids = a;
        ids.insert(ids.end(), b.begin(), b.end());
        const int n0 = (int)a.size(), ne = (int)ids.size();
        const fbr::Tensor& te = enc.get("token_embd.weight");
        for (int i = 0; i < ne; i++)
            qfn::deq(te.type, te.row(ids[i]), TD, h_emb + (size_t)i * TD);

        const int nch = (ne + MT - 1) / MT;
        const size_t mb = meta_size();
        vector<int> segs;
        for (int c = 0; c < nch; c++)
            segs.push_back(meta(*(Meta*)(h_meta + c * mb), c * MT, std::min(ne, (c + 1) * MT), n0));

        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
            CK(cudaMemcpyAsync(EX, h_emb, (size_t)ne * TD * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(metas, h_meta, nch * mb, cudaMemcpyHostToDevice, st));
        } });

        int ran[2] = { -1, -1 };   // the last pieces of the last two layers: each frees its slot
        for (int l = 0; l < TL; l++) {
            const TextLayer& y = tl[l];
            uint8_t* w = tw[l % 2];
            r.push_back({ K_COPY, l, [=, &y](cudaStream_t st) { CK(cudaMemcpyAsync(w, y.host, y.size, cudaMemcpyHostToDevice, st)); }, 1,
                          ran[l % 2], (uint32_t)y.size });
            for (int c = 0; c < nch; c++) {
                const int a = c * MT, T = std::min(ne, a + MT) - a, ns = segs[c];
                const Meta* md = (const Meta*)(metas + c * mb);
                r.push_back({ K_ITEXT, l, [=, this, &y](cudaStream_t st) { layer(y, w, a, T, ns, md, c == 0, st); } });
            }
            ran[l % 2] = (int)r.size() - 1;
        }
    }

    // EX's rows, a sequence's n0 then another's n1, through the encoder's last norm and the adapter into ctx (the second's after
    // max_text rows)
    void adapt(int n0, int n1, vector<Piece>& r) {
        const int ne = n0 + n1;
        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
            op_rms(EX, TD, EX, TD, onorm, 1, ne, TD, eps, st);
            gemm(tproj, EX, AX, ne, aact, st);
            op_bias(AX, b_tproj, ne, D, st);
        } });
        for (const TextBlock& b : tb)
            r.push_back({ K_ITEXT, -1, [=, this, &b](cudaStream_t st) { adapter(b, n0, n1, st); } });
        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
            op_copy(ctx, AX, (size_t)n0 * D, st);
            if (n1)
                op_copy(ctx + (size_t)max_text * D, AX + (size_t)n0 * D, (size_t)n1 * D, st);
        } });
    }

    // a text layer (weights at w) over the encoder's rows a .. a + T - 1; first: the layer's first piece, whose sequences start
    void layer(const TextLayer& y, uint8_t* w, int a, int T, int nseg, const Meta* md, bool first, cudaStream_t st) {
        auto at = [&](Mat m) {
            m.p = w + (size_t)m.p;
            return m;
        };
        auto vec = [&](const float* p) { return (const float*)(w + (size_t)p); };
        const size_t kvs = (size_t)KP * AKV * AD;
        float* x = EX + (size_t)a * TD;
        int have = -1;

        op_rms(x, TD, EH, TD, vec(y.ln1), 1, T, TD, eps, st);
        if (y.attn) {
            float* qg = qkvb;   // per head: q | gate
            gemm(at(y.q), EH, qg, T, tact, have, st);
            gemm(at(y.k), EH, kk, T, tact, have, st);
            gemm(at(y.v), EH, vv, T, tact, have, st);
            op_rms(qg, 2 * AD, q, AD, vec(y.qn), 1, T * AH, AD, eps, st);
            op_rms(kk, AD, kk, AD, vec(y.kn), 1, T * AKV, AD, eps, st);
            op_rope(q, T * AH, AD, AH, 64, rope_base, md, st);
            op_rope(kk, T * AKV, AD, AKV, 64, rope_base, md, st);
            op_kv_append(kk, vv, Kc, Vc, kvs, KV_F16, AKV, T, md, st);
            op_attn(q, Kc, Vc, kvs, KV_F16, AH, AKV, qg, yb, T, nseg, max_text, md, nullptr, st, att_tmp);
            gemm(at(y.o), yb, EY, T, tact, st);
        } else {
            if (first) {
                CK(cudaMemsetAsync(gst, 0, (size_t)2 * GV * GD * GD * 4, st));
                CK(cudaMemsetAsync(tails, 0, (size_t)2 * 3 * QKV * 4, st));
            }
            gemm(at(y.qkv), EH, qkvb, T, tact, have, st);
            gemm(at(y.gate), EH, z, T, tact, have, st);
            gemm(at(y.beta), EH, bb, T, tact, have, st);
            gemm(at(y.alpha), EH, aa, T, tact, have, st);
            op_conv_silu(qkvb, tails, 3 * QKV, vec(y.conv), T, QKV, md, st);
            op_l2heads(qkvb, T, QKV, 32, GD, st);
            op_gdn(qkvb, bb, aa, vec(y.A), vec(y.dtb), gst, 0, (size_t)GV * GD * GD, yb, GV, T, md, st);
            op_rms(yb, GD, yb, GD, vec(y.sn), 1, T * GV, GD, eps, st);
            op_silumul(yb, z, (size_t)T * TD, st);
            gemm(at(y.out), yb, EY, T, tact, st);
        }
        op_add(x, EY, (size_t)T * TD, st);

        have = -1;
        op_rms(x, TD, EH, TD, vec(y.ln2), 1, T, TD, eps, st);
        gemm(at(y.fgate), EH, fg, T, tact, have, st);
        gemm(at(y.fup), EH, fu, T, tact, have, st);
        op_swiglu(fg, fu, (size_t)T * TFF, st);
        gemm(at(y.fdown), fg, EY, T, tact, st);
        op_add(x, EY, (size_t)T * TD, st);
    }

    // an adapter block over AX: the prompt's n0 rows and the empty one's n1, each attending to its own
    void adapter(const TextBlock& b, int n0, int n1, cudaStream_t st) {
        const int ne = n0 + n1, len[2] = { n0, n1 }, ns = n1 ? 2 : 1;
        int have = -1;
        op_rms(AX, D, AN, D, b.n1, 1, ne, D, 1e-6f, st);
        gemm(b.qkv, AN, AQKV, ne, aact, st);
        op_bias(AQKV, b.bqkv, ne, 3 * D, st);
        void* to[3] = { AQ, AK, AV };
        const float* norm[3] = { b.qn, b.kn, nullptr };
        for (int i = 0; i < 3; i++) {
            CK(cudaMemcpy2DAsync(AC, D * 4, AQKV + i * D, 3 * D * 4, D * 4, ne, cudaMemcpyDeviceToDevice, st));
            for (int s = 0, r0 = 0; s < ns; r0 += len[s++])
                op_head_norm(AC + (size_t)r0 * D, norm[i], trot, true, (uint8_t*)to[i] + (size_t)r0 * D * 2, len[s], H, st);
        }
        for (int s = 0, r0 = 0; s < ns; r0 += len[s++]) {
            const size_t o = (size_t)r0 * D * 2;
            op_attn128((uint8_t*)AQ + o, (uint8_t*)AK + o, (uint8_t*)AV + o, AC + (size_t)r0 * D, 0, len[s], len[s], H, H, false, st);
        }
        gemm(b.o, AC, AN, ne, aact, st);
        op_bias(AN, b.bo, ne, D, st);
        op_add(AX, AN, (size_t)ne * D, st);

        float* gate = AU + (size_t)ne * FF;
        op_rms(AX, D, AN, D, b.n2, 1, ne, D, 1e-6f, st);
        gemm(b.up, AN, AU, ne, aact, have, st);
        gemm(b.gate, AN, gate, ne, aact, have, st);
        op_bias(AU, b.bup, ne, FF, st);
        op_bias(gate, b.bgate, ne, FF, st);
        op_situ(AU, FF, gate, FF, AG, ne, FF, st);
        gemm(b.down, AG, AN, ne, aact, st);
        op_bias(AN, b.bdown, ne, D, st);
        op_add(AX, AN, (size_t)ne * D, st);
    }

    // the n rows of X through a block, rot: their rotary embedding. The projections and the MLP by RM rows, the attention by
    // RA queries
    void block(const Block& y, int layer, int n, const float* rt, vector<Piece>& r) {
        for (int a = 0; a < n; a += RM) {
            const int b = std::min(a + RM, n), k = b - a;
            r.push_back({ K_DENOISE, layer, [=, this, &y](cudaStream_t st) {
                const float* turn = rt + (size_t)a * 128;
                const size_t o = (size_t)a * D * 2;
                int have = -1;
                op_rms_mod(X, y.n1, mod, Hn, a, b, D, st);
                gemm(y.q, Hn, C, k, act, have, st);
                op_head_norm(C, y.qn, turn, true, (uint8_t*)Q + o, k, H, st);
                gemm(y.k, Hn, C, k, act, have, st);
                op_head_norm(C, y.kn, turn, true, (uint8_t*)K + o, k, H, st);
                gemm(y.v, Hn, C, k, act, have, st);
                op_head_norm(C, nullptr, turn, true, (uint8_t*)V + o, k, H, st);
            } });
        }

        for (int a = 0; a < n; a += RA) {
            const int b = std::min(a + RA, n);
            r.push_back({ K_DENOISE, layer, [=, this, &y](cudaStream_t st) {
                op_attn128(Q, K, V, C, a, b, n, H, H, false, st);
                gemm(y.o, C, Hn, b - a, act, st);
                op_add_gated(X, Hn, mod, mod, 0, a, b, D, st);
            } });
        }

        for (int a = 0; a < n; a += RM) {
            const int b = std::min(a + RM, n), k = b - a;
            r.push_back({ K_DENOISE, layer, [=, this, &y](cudaStream_t st) {
                const float* m = mod + 3 * D;
                op_rms_mod(X, y.n2, m, Hn, a, b, D, st);
                gemm(y.up, Hn, U, k, act, st);
                op_situ(U, 2 * FF, U + FF, 2 * FF, G, k, FF, st);
                gemm(y.down, G, C, k, act, st);
                op_add_gated(X, C, m, m, 0, a, b, D, st);
            } });
        }
    }

    // a pass over the image's I tokens and the T of text c (s: the prompt's 0, the negative's 1, without block SKIP); the
    // velocity into v
    void pass(int s, int I, int T, const float* c, float* v, vector<Piece>& r) {
        const int n = I + T;
        r.push_back({ K_DENOISE, -1, [=, this](cudaStream_t st) {
            op_gemmf(emb.p, emb.ftype(), lat, X, I, D, CH, 1, st);
            op_bias(X, b_emb, I, D, st);
            lora(emb, lat, X, I, st);
            op_copy(X + (size_t)I * D, c, (size_t)T * D, st);
        } });

        for (int l = 0; l < NL; l++)
            if (!s || l != SKIP)
                block(blocks[l], l, n, rot[s], r);

        r.push_back({ K_DENOISE, -1, [=, this](cudaStream_t st) {
            for (int a = 0; a < I; a += RA) {
                const int b = std::min(a + RA, I);
                op_rms_mod(X, fnorm, head, Hn, a, b, D, st);
                op_gemmf(out.p, out.ftype(), Hn, v + (size_t)a * CH, b - a, CH, D, 1, st);
                lora(out, Hn, v + (size_t)a * CH, b - a, st);
            }
        } });
    }

    void step(const Task& t, int i, vector<Piece>& r) {
        const int I = image_rows(t);
        const size_t n = (size_t)I * CH;
        const float s0 = sigma(t, i), s1 = sigma(t, i + 1);
        const double at = s0 * 1000.f;
        for (int j = 0; j < 128; j++) {
            const double a = at * std::pow(10000.0, -j / 128.0);
            h_time[j] = (float)std::cos(a);
            h_time[128 + j] = (float)std::sin(a);
        }

        r.push_back({ K_DENOISE, -1, [=, this](cudaStream_t st) {
            float *in = temb, *hid = temb + 256, *e = hid + D;
            CK(cudaMemcpyAsync(in, h_time, 256 * 4, cudaMemcpyHostToDevice, st));
            gemv(time1, in, hid, 1, st);
            op_add(hid, b_time1, D, st);
            op_silu_scale(hid, D, 1, st);
            gemv(time2, hid, e, 1, st);
            op_add(e, b_time2, D, st);
            gemv(smod, e, mod, 1, st);
            op_add(mod, b_smod, 6 * D, st);
            gemv(hmod, e, head, 1, st);
            op_add(head, b_hmod, 2 * D, st);
        } });

        pass(0, I, tlen[0], ctx, vel, r);
        if (distilled || (t.dream && 2 * i >= t.steps)) {   // (a frame's last half unguided: much the same picture, a fifth sooner)
            r.push_back({ K_DENOISE, -1, [=, this](cudaStream_t st) { op_axpy(lat, vel, s1 - s0, n, st); } });
            return;
        }
        pass(1, I, tlen[1], neg, v0, r);

        r.push_back({ K_DENOISE, -1, [=, this](cudaStream_t st) {
            op_axpy(vel, v0, -1, n, st);
            op_axpy(v0, vel, GUIDE, n, st);
            op_copy(vel, v0, n, st);
            op_axpy(lat, vel, s1 - s0, n, st);
        } });
    }
};

// Residual view (rt/dream.h) with MOSS-Image: the language model's last rows in place of a prompt's tokens, between the empty
// prompt's template rows, through the encoder's last norm and the adapter. Qwen3.5 9B's own as they are (the text encoder is
// that model), another's through a linear map fitted to the 9B's (dream_map). Each text row less dream_no_text times the
// direction of lettering (rt/moss_letters.h), as FLUX 3's. Without the distillation LoRA the second pass's text is the
// empty prompt
struct Dreamer : Model, img::Dreaming {
    static constexpr int ROWS = 72;          // a frame's rows of the language model at most
    static constexpr int SPECIAL = 248044;   // Qwen3.5's first special token: the chat template's from here on
    // the empty prompt in Qwen3.5's tokens: the chat template around nothing
    static constexpr int EMPTY[] = { 248045, 846, 198, 248046, 198, 248045, 74455, 198, 248068, 198 };
    static constexpr int NE = (int)std::size(EMPTY);

    // the map's file: "MSV1", int32 K, D, then f32 bias[D], mean[D], bf16 W[D][K]: a row is mean + gain (W x + bias - mean)
    int K = TD;   // floats a row of the language model's (TD and no map: the 9B's)
    vector<float> bias, mean;
    vector<uint16_t> W;
    uint16_t* w = nullptr;
    float *erows, *cneg, *dbase;   // on the GPU: the empty prompt's encoder rows, before the norm, and its prompt rows; the map's base
    float *h_rows, *h_base;        // pinned
    bool ready = false;            // erows and cneg hold them
    int mine = 0;                  // lat holds a frame of this many pixels a side
    vector<float> letters;         // the direction of lettering in the 9B's rows

    Dreamer() {
        g_mind.K = K;
        g_mind.special = SPECIAL;
        for (uint16_t b : kMossLetters)
            letters.push_back(fbm::bf16(b));
    }

    bool map(const string& path) {
        std::ifstream f(path, std::ios::binary);
        char magic[4] = {};
        int32_t h[2] = {};
        f.read(magic, 4);
        f.read((char*)h, sizeof h);
        if (!f || memcmp(magic, "MSV1", 4) || h[1] != TD)
            return false;

        K = h[0];
        auto get = [&](auto& v, size_t n) {
            v.resize(n);
            f.read((char*)v.data(), n * sizeof v[0]);
        };
        get(bias, TD);
        get(mean, TD);
        get(W, (size_t)TD * K);
        g_mind.K = K;
        return !!f;
    }

    size_t bytes() override { return Model::bytes() + W.size() * 2 + ((size_t)NE * TD + NE * D + TD) * 4 + 4096; }
    size_t host_bytes() override { return Model::host_bytes() + ((size_t)ROWS * std::max(K, TD) + TD) * 4 + 4096; }

    void place(Space* gpu, Space* host) override {
        Model::place(gpu, host);
        auto take = [](Space* s, size_t n, const char* l) {
            uint8_t* p = s->alloc(n, l);
            if (!p) {
                fprintf(stderr, "%s: out of space for %s\n", s->name.c_str(), l);
                exit(1);
            }

            return p;
        };
        erows = (float*)take(gpu, (size_t)NE * TD * 4, "image workspace");
        cneg = (float*)take(gpu, (size_t)NE * D * 4, "image workspace");
        dbase = (float*)take(gpu, TD * 4, "image workspace");
        h_rows = (float*)take(host, (size_t)ROWS * std::max(K, TD) * 4, "image staging");
        h_base = (float*)take(host, TD * 4, "image staging");
        if (!W.empty()) {
            w = (uint16_t*)take(gpu, W.size() * 2, "image weights");
            CK(cudaMemcpy(w, W.data(), W.size() * 2, cudaMemcpyHostToDevice));
            vector<uint16_t>().swap(W);
        }
    }

    void lora_prompt() override {
        Model::lora_prompt();
        ready = false;
    }

    shared_ptr<Task> frame(uint32_t id, uint64_t client, const Look& k) override {
        auto t = frame_of(id, client, k, (int)std::sqrt(max_px));
        t->prompt.assign(1, 0);   // (valid's)
        if (distilled)
            t->steps = distilled;
        if (const float a = std::clamp(k.noise, 0.01f, 1.f); t->dream == 2)
            t->from = (float)(a / (SHIFT - (SHIFT - 1) * a));   // sigma's inverse
        return t;
    }

    const uint8_t* picture(const Task& t) override {
        const uint8_t* p = Model::picture(t);
        if (p && t.dream)
            settle(p, t.w, t.h, t.dream == 2);
        return p;
    }

    vector<Piece> plan(Task& t) override {
        if (!t.dream) {
            mine = 0;
            return Model::plan(t);
        }

        Frame& f = static_cast<Frame&>(t);
        vector<Piece> r;
        pic = false;
        lora_copy(r);
        if (t.phase) {
            if (t.dream == 2 && t.phase > 1 && t.phase < t.steps - 1)   // the model's state by now
                state(f, g_mind.take(h_rows, std::min(f.tokens, ROWS), f.upto), r);
            step(t, t.phase - 1, r);
            if (t.phase == t.steps) {
                decode(image_rows(t), t.w, t.h, sigma(t, t.phase), r);
                pic = true;
                lora_up = false;
            }
            return r;
        }

        begin(f, g_mind.take(h_rows, std::min(f.tokens, ROWS), f.upto), r);
        return r;
    }

    // a frame's first phase, from the n rows at h_rows
    void begin(Frame& f, int n, vector<Piece>& r) {
        if (mine != f.w)   // no picture to go on from
            f.dream = 1, f.from = 1;
        if (!ready)
            negatives(r);

        const size_t nl = (size_t)image_rows(f) * CH;
        const float a = sigma(f, 0);
        if (f.dream == 2)
            r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) { op_copy(vel, lat, nl, st); } });
        state(f, n, r);
        start(f, r);   // the noise into lat
        if (f.dream == 2)
            r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
                op_axpy(lat, lat, a - 1, nl, st);
                op_axpy(lat, vel, 1 - a, nl, st);
            } });
        mine = f.w;
        last.clear();   // ctx holds no prompt's rows
        frames++;
    }

    // the empty prompt's encoder rows into erows, its prompt rows into cneg
    void negatives(vector<Piece>& r) {
        encode(vector<int>(std::begin(EMPTY), std::end(EMPTY)), {}, r);
        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) { op_copy(erows, EX, (size_t)NE * TD, st); } });
        adapt(NE, 0, r);
        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) { op_copy(cneg, ctx, (size_t)NE * D, st); } });
        ready = true;
    }

    // ctx from the n rows at h_rows: the empty prompt's first rows, them (mapped), its last rows; and the negative
    void state(Frame& f, int n, vector<Piece>& r) {
        const float gain = f.gain;
        for (int j = 0; w && j < TD; j++)
            h_base[j] = gain * bias[j] + (1 - gain) * mean[j] - f.no_text * letters[j];
        if (!w && n > 1 && gain != 1) {   // no map: each row gain times as far from the rows' mean (a norm comes next)
            vector<float> m(TD);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < TD; j++)
                    m[j] += h_rows[(size_t)i * TD + j] / n;
            for (int i = 0; i < n; i++)
                for (int j = 0; j < TD; j++)
                    h_rows[(size_t)i * TD + j] = m[j] + gain * (h_rows[(size_t)i * TD + j] - m[j]);
        }
        for (int i = 0; !w && i < n; i++)
            for (int j = 0; j < TD; j++)
                h_rows[(size_t)i * TD + j] -= f.no_text * letters[j];
        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
            float* x = EX + (size_t)PRE * TD;
            CK(cudaMemcpyAsync(EX, erows, (size_t)PRE * TD * 4, cudaMemcpyDeviceToDevice, st));
            if (!w) {
                CK(cudaMemcpyAsync(x, h_rows, (size_t)n * TD * 4, cudaMemcpyHostToDevice, st));
            } else if (n) {
                CK(cudaMemcpyAsync(AU, h_rows, (size_t)n * K * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(dbase, h_base, TD * 4, cudaMemcpyHostToDevice, st));
                op_gemmf(w, 2, AU, x, n, TD, K, 1, st);
                op_axpy(x, x, gain - 1, (size_t)n * TD, st);
                op_bias(x, dbase, n, TD, st);
            }
            CK(cudaMemcpyAsync(x + (size_t)n * TD, erows + (size_t)PRE * TD, (size_t)POST * TD * 4, cudaMemcpyDeviceToDevice, st));
        } });
        tlen[0] = PRE + n + POST;
        adapt(tlen[0], 0, r);

        neg = cneg;
        tlen[1] = NE;
        turn_rows(f, r);
    }
};

// --mode dream with MOSS-Image, for fitting maps and trying frames. The file is a list of:
//   enc <token ids>      the text encoder's last rows before its norm, [tokens][TD] f32, appended to <file>.rows
//   pic <out.ppm> <w> <h> <steps> <seed> <rows> <token ids>
//                        a frame from the encoder's last rows of the tokens (the last `rows` of them before the chat
//                        template's), as Qwen3.5 9B's would be
//   taps <out.ppm> <w> <h> <steps> <seed> <gain> <no_text> <file>
//                        a frame from the language model's rows in the file (f32, K each), through the map
// with the LoRAs of the list in force (image_loras)
inline int dream(Model& m, const string& file, const string& loras) {
    Spaces sp;
    const size_t vram = m.bytes(), ram = m.host_bytes();
    m.place(sp.add("image", m.dev, vram), sp.add("image host", -1, ram));
    cu_init();
    CK(cudaGetLastError());
    m.lora_host = sp.add("image LoRAs", -1, 0);
    if (string why; !m.loras(loras, why)) {
        fprintf(stderr, "%s\n", why.c_str());
        return 1;
    }

    const cudaStream_t st = cudaStreamPerThread;   // fbcu's
    auto run = [&](vector<Piece> r) {
        for (Piece& p : r)
            p.run(st);
        CK(cudaStreamSynchronize(st));
    };

    Dreamer* d = dynamic_cast<Dreamer*>(&m);
    std::ifstream in(file);
    std::ofstream out;
    vector<float> rows;
    int n = 0;
    const uint64_t t0 = now_ns();
    for (string line; std::getline(in, line);) {
        std::istringstream s(line);
        string what, name;
        Dreamer::Frame t;
        int k = 0;
        s >> what;
        auto picture = [&](int rows) {
            t.prompt.assign(1, 0);
            t.dream = 1;
            vector<Piece> r;
            d->lora_copy(r);
            d->begin(t, rows, r);
            run(r);
            for (t.phase = 1; t.phase <= t.steps; t.phase++)
                run(d->plan(t));
            std::ofstream o(name, std::ios::binary);
            o << "P6\n" << t.w << " " << t.h << "\n255\n";
            o.write((const char*)m.picture(t), (size_t)t.w * t.h * 3);
        };
        if (what == "taps" && d) {
            string from;
            s >> name >> t.w >> t.h >> t.steps >> t.seed >> t.gain >> t.no_text >> from;
            std::ifstream f(from, std::ios::binary | std::ios::ate);
            const int rows = std::min((int)(f.tellg() / (d->K * 4)), Dreamer::ROWS);
            f.seekg(0);
            f.read((char*)d->h_rows, (size_t)rows * d->K * 4);
            picture(rows);
            n++;
            continue;
        }
        if (what == "pic")
            s >> name >> t.w >> t.h >> t.steps >> t.seed >> k;
        else if (what != "enc")
            continue;

        vector<int> ids;
        for (int x; s >> x && (int)ids.size() < m.max_text;)
            ids.push_back(x);
        vector<Piece> r;
        m.encode(ids, {}, r);
        run(r);
        rows.resize(ids.size() * Model::TD);
        CK(cudaMemcpy(rows.data(), m.EX, rows.size() * 4, cudaMemcpyDeviceToHost));
        if (what == "enc") {
            if (!out.is_open())
                out.open(file + ".rows", std::ios::binary);
            out.write((const char*)rows.data(), rows.size() * 4);
        } else if (d) {
            vector<int> at;   // the last k rows of the text's tokens
            for (int i = (int)ids.size() - 1; i >= 0 && (int)at.size() < std::min(k, Dreamer::ROWS); i--)
                if (ids[i] < Dreamer::SPECIAL)
                    at.insert(at.begin(), i);
            for (size_t i = 0; i < at.size(); i++)
                memcpy(d->h_rows + i * Model::TD, rows.data() + (size_t)at[i] * Model::TD, Model::TD * 4);
            picture((int)at.size());
        }

        if (++n % 100 == 0)
            printf("%d in %.0f s\n", n, (now_ns() - t0) / 1e9), fflush(stdout);
    }

    printf("%d in %.1f s\n", n, (now_ns() - t0) / 1e9);
    return 0;
}

}   // namespace moss
