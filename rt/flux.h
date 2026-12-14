#pragma once
// FLUX 3 Image (model/flux-3-image-klein.h), text to image. A flow-matching transformer turns noise into the latents of an
// image, 16 x 16 pixels a token, which the FLUX.2 VAE's decoder turns into pixels. Its text is Qwen3-VL 4B's hidden states
// after 8 of its layers. The forward pass (Diffusers' transformer_flux3.py):
//   prompt: c = W_txt [h_4 | h_8 | .. | h_32], the prompt padded to a multiple of 80 tokens
//   a step from noise level t to t': temb = time(t) + ref(t') for the image, time(0) + ref(t') for the text
//     5 blocks over the text's tokens, 5 over the image's, then 28 over both:  y = (1 + scale) LN(x) + shift,
//     x += gate (W_o attention(W_q y, W_k y, W_v y) + W_down SwiGLU(W_in y)); shift, scale, gate from W SiLU(temb)
//     x_t' = x_t + (t' - t) W_out ((1 + scale) LN(x) + shift)
// The text encoder's weights stay in pinned host memory; its layers pass through the workspace as they run, which the three
// parts share. LoRAs of the transformer's matrices stay there too, and are copied into what the decoder has of the workspace
// and the other two parts do not, for the steps until it runs: each product of a matrix they change adds B (A x).
#include "../src/std.h"
#include <cmath>
#include "../cuda/fbcu.h"
#include "flux_ops.h"
#include "image.h"
#include "model.h"
#include "ops.h"
#include "qfn.h"

namespace flux {

using img::Piece;
using img::Task;

// a weight matrix [N][K], quantized or float
struct Mat {
    const fbr::Tensor* t = nullptr;
    uint8_t* p = nullptr;
    int N = 0, K = 0;
    int R = 0;   // its LoRAs' ranks together (0: none): A [R][K], then B [N][R], bf16
    uint8_t* lora = nullptr;

    int ftype() const { return t->type == fb::T_F32 ? 0 : t->type == fb::T_F16 ? 1 : t->type == fb::T_BF16 ? 2 : -1; }   // op_gemmf's
};

struct Model : img::Model {
    // the transformer
    static constexpr int D = 3072, H = 24, FF = 9216;
    static constexpr int NM = 5, NS = 28;   // blocks of one kind of token, joint blocks
    static constexpr int CH = 128;          // a latent token's channels
    static constexpr int TPAD = 80;         // the prompt is padded to a multiple of this

    // the text encoder: its first TL layers, a feature after every TAP-th
    static constexpr int TD = 2560, TH = 32, TKV = 8, TFF = 9728, TL = 32, TAP = 4;
    static constexpr int PAD = 151643;   // its padding token

    // a piece's size
    static constexpr int RM = 512;              // rows of the projections and the MLP
    static constexpr int RA = 1024;             // queries
    static constexpr size_t STRIP = 32 << 20;   // bytes of the decoder's normalized strip of an image

    fbr::Model dit, enc, vae;

    struct Block {
        Mat q, k, v, o, in, down;
        float *qn, *kn;
    };

    struct TextLayer {
        Mat q, k, v, o, gate, up, down;   // offsets into the layer's weights, as the norms
        float *qn, *kn, *ln1, *ln2;
        uint8_t* host;   // the weights
        size_t size;
    };

    struct Conv {
        string name;
        void* w = nullptr;
        float* b = nullptr;
        int ci = 0, co = 0, ks = 3;   // channels as padded for op_conv
    };

    struct Norm {
        string name;
        float *w = nullptr, *b = nullptr;
        int c = 0;
    };

    struct Res {
        Norm n1, n2;
        Conv c1, c2;
        Conv cut;   // the 1 x 1 convolution of a residual that gets narrower
    };

    vector<Block> txt, image, joint;
    Mat emb, txt_in, time1, time2, ref1, ref2, mod_f, out;
    Mat mod_e[2], mod_s[2];   // the modulations of the first blocks and the joint ones: image, text
    vector<TextLayer> tl;
    size_t slot = 0;   // the largest text layer

    Conv pq, conv_in, conv_out, attn[4];   // attn: q, k, v, output
    Norm attn_n, norm_out;
    Res mid[2], ups[4][3];   // ups: from the smallest image
    Conv upc[3];
    float *lat_mean, *lat_sd;

    // device state between the phases
    float* ctx;     // [max_text][D]: the prompt, projected
    float* lat;     // [tokens][CH]: the latents
    float* vel;     // the last step's velocity
    float* rot;     // [max_text + tokens][128]: (cos, sin) of the tokens' rotary embedding
    uint8_t* rgb;   // the picture
    uint8_t* ws;    // the workspace

    // the LoRAs in force
    struct Edit {
        Mat* m;
        int R = 0;
        size_t at = 0;   // where its A is among them
        vector<const img::LoraPair*> pairs;
    };

    uint8_t *lw, *h_lora = nullptr;   // their place in the workspace, the products A x first; their weights' host copy
    size_t lw_size = 0;               // its bytes
    size_t lora_x = 0, lora_n = 0;    // the bytes of the products, of the weights
    bool lora_up = false;             // the workspace holds them

    // the workspace of a step
    float* temb;
    float *mode[2], *mods[2], *modf;   // the modulations: first blocks, joint blocks (image, text), output
    float *X, *Hn, *C, *U, *G;
    void *Q, *K, *V;   // f16
    CuAct act;

    // the workspace of the prompt: the weights of two layers in turn, then as a step's
    uint8_t* tw[2];
    float *TX, *TN, *TC, *TU, *feat, *trot;
    void *TQ, *TK, *TV;
    CuAct tact;

    // the decoder's: A and B in turn the image and its residual's hidden layer, S the normalized strip, S2 a strip's output
    uint8_t *A, *B, *S, *S2;
    float *part, *stat, *zero, *psum;

    // pinned host memory
    float *h_emb, *h_rot, *h_trot, *h_lat, *h_time;
    int* h_row;
    uint8_t* h_rgb;

    vector<int> last;      // the prompt ctx holds
    int rot_key[3] = {};   // the text length and image size rot holds
    bool pic = false;

    int tokens() const { return (max_px + 255) / 256; }

    bool load(const string& package, bool direct) override {
        if (!dit.load(package, false, direct) || !enc.load(package + "#encoder.manifest.txt", false, direct) ||
            !vae.load(package + "#vae.manifest.txt", false, direct))
            return false;

        max_text = 1040;
        auto mat = [](fbr::Model& m, const string& n) {
            const fbr::Tensor& t = m.get(n);
            return Mat{ &t, nullptr, (int)t.ne[1], (int)t.ne[0] };
        };

        auto block = [&](const string& n) {
            Block b{};
            b.q = mat(dit, n + "q_proj.weight");
            b.k = mat(dit, n + "k_proj.weight");
            b.v = mat(dit, n + "v_proj.weight");
            b.o = mat(dit, n + "attn_out.weight");
            b.in = mat(dit, n + "mlp_in.weight");
            b.down = mat(dit, n + "mlp_out.weight");
            return b;
        };

        for (int i = 0; i < NM; i++) {
            txt.push_back(block("txt_mode_blocks." + to_string(i) + "."));
            image.push_back(block("content_mode_blocks.image." + to_string(i) + "."));
        }
        for (int i = 0; i < NS; i++)
            joint.push_back(block("single_blocks." + to_string(i) + "."));

        emb = mat(dit, "emb_in.image.weight");
        txt_in = mat(dit, "txt_in.weight");
        time1 = mat(dit, "time_in.in_layer.weight");
        time2 = mat(dit, "time_in.out_layer.weight");
        ref1 = mat(dit, "ref_time_in.in_layer.weight");
        ref2 = mat(dit, "ref_time_in.out_layer.weight");
        const char* kinds[] = { "image", "txt" };
        for (int i = 0; i < 2; i++) {
            mod_e[i] = mat(dit, string("early_stream_modulations.") + kinds[i] + ".lin.weight");
            mod_s[i] = mat(dit, string("single_stream_modulations.") + kinds[i] + ".lin.weight");
        }
        mod_f = mat(dit, "final_layer.image.adaLN_modulation.1.weight");
        out = mat(dit, "final_layer.image.linear.weight");

        for (int i = 0; i < TL; i++) {
            const string n = "blk." + to_string(i) + ".";
            TextLayer y{};
            y.q = mat(enc, n + "attn_q.weight");
            y.k = mat(enc, n + "attn_k.weight");
            y.v = mat(enc, n + "attn_v.weight");
            y.o = mat(enc, n + "attn_output.weight");
            y.gate = mat(enc, n + "ffn_gate.weight");
            y.up = mat(enc, n + "ffn_up.weight");
            y.down = mat(enc, n + "ffn_down.weight");
            tl.push_back(y);
        }

        auto conv = [&](const string& n, int ci = 0, int co = 0) {
            const fbr::Tensor& t = vae.get("decoder." + n + ".weight");   // [co][ci][ks][ks]
            Conv c;
            c.name = n;
            c.ci = ci ? ci : (int)t.ne[2];
            c.co = co ? co : (int)t.ne[3];
            c.ks = (int)t.ne[0];
            return c;
        };

        auto norm = [&](const string& n) {
            Norm c;
            c.name = n;
            c.c = (int)vae.get("decoder." + n + ".weight").ne[0];
            return c;
        };

        auto res = [&](const string& n) {
            Res r;
            r.n1 = norm(n + ".norm1");
            r.n2 = norm(n + ".norm2");
            r.c1 = conv(n + ".conv1");
            r.c2 = conv(n + ".conv2");
            if (vae.find("decoder." + n + ".nin_shortcut.weight"))
                r.cut = conv(n + ".nin_shortcut");
            return r;
        };

        pq = conv("post_quant_conv", 32, 64);
        conv_in = conv("conv_in", 64);
        conv_out = conv("conv_out", 0, 64);
        attn_n = norm("mid.attn_1.norm");
        norm_out = norm("norm_out");
        const char* parts[] = { "q", "k", "v", "proj_out" };
        for (int i = 0; i < 4; i++)
            attn[i] = conv(string("mid.attn_1.") + parts[i]);
        for (int i = 0; i < 2; i++)
            mid[i] = res("mid.block_" + to_string(i + 1));
        for (int u = 0; u < 4; u++) {
            for (int i = 0; i < 3; i++)
                ups[u][i] = res("up." + to_string(3 - u) + ".block." + to_string(i));
            if (u < 3)
                upc[u] = conv("up." + to_string(3 - u) + ".upsample.conv");
        }

        return true;
    }

    vector<Mat*> mats() {   // the transformer's
        vector<Mat*> r{ &emb, &txt_in, &time1, &time2, &ref1, &ref2, &mod_e[0], &mod_e[1], &mod_s[0], &mod_s[1], &mod_f, &out };
        for (auto* v : { &txt, &image, &joint })
            for (Block& b : *v)
                for (Mat* m : { &b.q, &b.k, &b.v, &b.o, &b.in, &b.down })
                    r.push_back(m);
        return r;
    }

    vector<Res*> residuals() {
        vector<Res*> r{ &mid[0], &mid[1] };
        for (auto& u : ups)
            for (Res& x : u)
                r.push_back(&x);
        return r;
    }

    vector<Conv*> convs() {
        vector<Conv*> r{ &pq, &conv_in, &conv_out, &attn[0], &attn[1], &attn[2], &attn[3], &upc[0], &upc[1], &upc[2] };
        for (Res* x : residuals())
            for (Conv* c : { &x->c1, &x->c2, &x->cut })
                if (c->ci)
                    r.push_back(c);
        return r;
    }

    vector<Norm*> norms() {
        vector<Norm*> r{ &attn_n, &norm_out };
        for (Res* x : residuals()) {
            r.push_back(&x->n1);
            r.push_back(&x->n2);
        }

        return r;
    }

    template <class F> static CuAct acts(F d, int rows, int k) {   // rows x k activations, quantized
        return { (int8_t*)d((size_t)rows * k), (float*)d((size_t)rows * k / 8), (float*)d((size_t)rows * k / 4) };
    }

    // every device buffer from dv(bytes, label)
    template <class F> void buffers(F dv) {
        for (Mat* m : mats())
            m->p = dv(m->t->size + 16, "image weights");
        for (auto* v : { &txt, &image, &joint })
            for (Block& b : *v) {
                b.qn = (float*)dv(512, "image weights");
                b.kn = (float*)dv(512, "image weights");
            }

        for (Conv* c : convs()) {
            c->w = dv((size_t)c->co * c->ks * c->ks * c->ci * 2, "image decoder");
            c->b = (float*)dv((size_t)c->co * 4, "image decoder");
        }
        for (Norm* n : norms()) {
            n->w = (float*)dv((size_t)n->c * 4, "image decoder");
            n->b = (float*)dv((size_t)n->c * 4, "image decoder");
        }
        lat_mean = (float*)dv(CH * 4, "image decoder");
        lat_sd = (float*)dv(CH * 4, "image decoder");

        const size_t nt = max_text, n = nt + tokens(), px = (size_t)tokens() * 256;
        ctx = (float*)dv(nt * D * 4, "image workspace");
        lat = (float*)dv((size_t)tokens() * CH * 4, "image workspace");
        vel = (float*)dv((size_t)tokens() * CH * 4, "image workspace");
        rot = (float*)dv(n * 512, "image workspace");
        rgb = dv(px * 3, "image workspace");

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

            temb = f(7 * D);
            for (int i = 0; i < 2; i++) {
                mode[i] = f(3 * D);
                mods[i] = f(3 * D);
            }
            modf = f(2 * D);
            X = f(n * D);
            Q = d(n * D * 2);
            K = d(n * D * 2);
            V = d(n * D * 2);
            Hn = f((size_t)RA * D);
            C = f((size_t)RA * D);
            U = f((size_t)RM * 2 * FF);
            G = f((size_t)RM * FF);
            act = acts(d, RM, FF);

            used = 0;
            for (int i = 0; i < 2; i++)
                tw[i] = d(slot);
            TX = f(nt * TD);
            TN = f(nt * TD);
            TC = f(nt * TH * 128);
            TU = f(nt * 2 * TFF);
            feat = f(nt * TD * (TL / TAP));
            trot = f(nt * 128);
            TQ = d(nt * TH * 256);
            TK = d(nt * TKV * 256);
            TV = d(nt * TKV * 256);
            tact = acts(d, (int)nt, TD * (TL / TAP));

            used = top;
            lw = d(lora_min);
            const size_t before = lw - base;
            used = 0;
            A = d(px * 512);
            B = d(px * 256);
            S = d(STRIP);
            S2 = d(STRIP);
            part = f(px / 1024 * 64 + 64);
            stat = f(64);
            psum = f(1024);
            zero = f(px / 64 + 64);
            lw_size = top - before;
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

    // a text layer's tensors: name, matrix or norm, bytes
    struct TextPart {
        const char* name;
        Mat* m;
        float** f;
        size_t size;
    };

    static vector<TextPart> text_parts(TextLayer& y) {
        vector<TextPart> r;
        for (Mat* m : { &y.q, &y.k, &y.v, &y.o, &y.gate, &y.up, &y.down })
            r.push_back({ nullptr, m, nullptr, m->t->size + 16 });
        r.push_back({ "attn_norm", nullptr, &y.ln1, TD * 4 });
        r.push_back({ "ffn_norm", nullptr, &y.ln2, TD * 4 });
        r.push_back({ "attn_q_norm", nullptr, &y.qn, 512 });
        r.push_back({ "attn_k_norm", nullptr, &y.kn, 512 });
        return r;
    }

    // the text layers' weights one after the other from host, each tensor at its offset in its layer; all their bytes
    size_t text_layout(uint8_t* host) {
        size_t at = 0;
        slot = 0;
        for (TextLayer& y : tl) {
            size_t o = 0;
            for (const TextPart& p : text_parts(y)) {
                if (p.m)
                    p.m->p = (uint8_t*)o;
                else
                    *p.f = (float*)o;
                o += (p.size + 255) / 256 * 256;
            }

            y.host = host + at;
            y.size = o;
            at += o;
            slot = std::max(slot, o);
        }

        return at;
    }

    template <class F> void host_buffers(F dv) {
        const size_t nt = max_text;
        h_emb = (float*)dv(nt * TD * 4);
        h_rot = (float*)dv((nt + tokens()) * 512);
        h_trot = (float*)dv(nt * 512);
        h_lat = (float*)dv((size_t)tokens() * CH * 4);
        h_time = (float*)dv(3 * 256 * 4);
        h_row = (int*)dv(nt * 4);
        h_rgb = dv((size_t)tokens() * 256 * 3);
    }

    size_t host_bytes() override {
        size_t n = text_layout(nullptr);
        host_buffers([&](size_t c) {
            n += (c + 255) / 256 * 256;
            return (uint8_t*)nullptr;
        });

        return n + (1u << 20);
    }

    static void read(const fbr::Tensor& t, void* p) {
        if (!t.read(0, t.size, p)) {
            fprintf(stderr, "cannot read %s\n", t.path.c_str());
            exit(1);
        }
    }

    static vector<uint8_t> read(const fbr::Tensor& t) {
        vector<uint8_t> b(t.size);
        read(t, b.data());
        return b;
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
        auto qk = [&](vector<Block>& v, const string& n) {
            for (size_t i = 0; i < v.size(); i++) {
                upt(v[i].qn, dit.get(n + to_string(i) + ".norm.query_norm.scale"));
                upt(v[i].kn, dit.get(n + to_string(i) + ".norm.key_norm.scale"));
            }
        };
        qk(txt, "txt_mode_blocks.");
        qk(image, "content_mode_blocks.image.");
        qk(joint, "single_blocks.");

        enc.load_host("token_embd.weight");
        for (int i = 0; i < TL; i++)
            for (const TextPart& p : text_parts(tl[i]))
                read(p.m ? *p.m->t : enc.get("blk." + to_string(i) + "." + p.name + ".weight"),
                     tl[i].host + (p.m ? (size_t)p.m->p : (size_t)*p.f));

        for (Conv* c : convs()) {   // [co][ci][ks][ks] f32 -> [co][ks][ks][ci] f16, zeros in the padding
            const fbr::Tensor& t = vae.get("decoder." + c->name + ".weight");
            const auto w = read(t), b = read(vae.get("decoder." + c->name + ".bias"));
            const float* s = (const float*)w.data();
            const int ci = (int)t.ne[2], co = (int)t.ne[3], n = c->ks * c->ks;
            vector<uint16_t> d((size_t)c->co * n * c->ci);
            vector<float> bias(c->co);
            for (int o = 0; o < co; o++) {
                bias[o] = ((const float*)b.data())[o];
                for (int i = 0; i < ci; i++)
                    for (int k = 0; k < n; k++)
                        d[((size_t)o * n + k) * c->ci + i] = fbm::f16_from_soft(s[((size_t)o * ci + i) * n + k]);
            }

            up(c->w, d.data(), d.size() * 2);
            up(c->b, bias.data(), bias.size() * 4);
        }
        for (Norm* n : norms()) {
            upt(n->w, vae.get("decoder." + n->name + ".weight"));
            upt(n->b, vae.get("decoder." + n->name + ".bias"));
        }

        auto var = read(vae.get("bn.running_var"));
        for (int i = 0; i < CH; i++)
            ((float*)var.data())[i] = std::sqrt(((float*)var.data())[i] + 1e-4f);
        up(lat_sd, var.data(), var.size());
        upt(lat_mean, vae.get("bn.running_mean"));
    }

    // ---- an image

    static int text_rows(const Task& t) { return ((int)t.prompt.size() + TPAD - 1) / TPAD * TPAD; }
    static int image_rows(const Task& t) { return t.w / 16 * (t.h / 16); }

    // the noise level before step i: from 1 to 0
    static float sigma(const Task& t, int i) {
        const float s = t.from * (1.f - (float)i / t.steps);
        return 6.93f * s / (1 + 5.93f * s);
    }

    // whether a preview follows the first i steps
    static bool preview(const Task& t, int i) {
        for (int k = 1; k <= t.previews; k++)
            if (i == t.steps * k / (t.previews + 1))
                return true;
        return false;
    }

    int phases(const Task& t) override { return t.steps + 1; }

    const uint8_t* picture(const Task&) override { return pic ? h_rgb : nullptr; }

    vector<Piece> plan(Task& t) override {
        vector<Piece> r;
        pic = false;
        lora_copy(r);

        if (t.phase == 0) {
            start(t, r);
            if (last != t.prompt)
                prompt(t, r);
            return r;
        }

        step(t, t.phase - 1, r);
        if (t.phase == t.steps || preview(t, t.phase)) {
            decode(t, sigma(t, t.phase), r);
            pic = true;
            lora_up = false;
        }

        return r;
    }

    // ---- LoRAs

    // the matrices a set changes, laid out; the bytes of their weights (SIZE_MAX: not all of them are this model's)
    size_t edits(const img::LoraSet& s, vector<Edit>& e) {
        size_t at = 0;
        for (Mat* m : mats()) {
            Edit x{ m };
            for (const img::LoraPair& p : s.pairs)
                if (p.matrix + ".weight" == m->t->name) {
                    if (p.K != m->K || p.N != m->N)
                        return SIZE_MAX;

                    x.pairs.push_back(&p);
                    x.R += p.rank;
                }

            if (!x.R)
                continue;

            x.R = (x.R + 31) / 32 * 32;
            x.at = at;
            at += ((size_t)x.R * (m->K + m->N) * 2 + 255) / 256 * 256;
            e.push_back(x);
        }

        size_t n = 0;
        for (Edit& x : e)
            n += x.pairs.size();
        return n == s.pairs.size() ? at : SIZE_MAX;
    }

    static size_t products(const vector<Edit>& e) {   // the bytes of A x
        int R = 0;
        for (const Edit& x : e)
            R = std::max(R, x.R);
        return (size_t)RA * R * 4;
    }

    size_t lora_bytes(const string& list) override {
        img::LoraSet s;
        vector<Edit> e;
        const size_t n = s.parse(list) ? edits(s, e) : SIZE_MAX;
        return n == SIZE_MAX ? n : products(e) + n;
    }

    size_t lora_room() override { return lw_size; }

    bool loras(const string& list, string& error) override {
        img::LoraSet s;
        vector<Edit> e;
        const size_t n = s.parse(list) ? edits(s, e) : SIZE_MAX, x = products(e);
        if (n == SIZE_MAX || x + n > lw_size) {
            error = n == SIZE_MAX ? "a LoRA for another model" : "more LoRAs than there is room for";
            return false;
        }

        vector<std::ifstream> f;
        for (size_t i = 0; i < s.files.size(); i++) {
            f.push_back(s.open((int)i));
            if (!f.back()) {
                error = "cannot read " + s.files[i];
                return false;
            }
        }

        auto clear = [&] {
            if (txt_in.R)   // the prompt's rows have its LoRA
                last.clear();
            for (Mat* m : mats())
                m->R = 0;
            lora_n = 0;
            lora_up = false;
            lora_host->release();
        };
        clear();
        if (!n)
            return true;

        h_lora = lora_host->reserve(n) ? lora_host->alloc(n, "LoRAs") : nullptr;
        if (!h_lora) {
            error = "no memory to pin for the LoRAs";
            return false;
        }

        memset(h_lora, 0, n);
        lora_x = x;
        for (Edit& y : e) {
            y.m->R = y.R;
            y.m->lora = lw + x + y.at;
            uint16_t *A = (uint16_t*)(h_lora + y.at), *B = A + (size_t)y.R * y.m->K;
            int r = 0;
            for (const img::LoraPair* p : y.pairs) {
                if (!s.read(f[p->file], p->a, p->rank, p->K, 1, A + (size_t)r * p->K, p->K) ||
                    !s.read(f[p->file], p->b, p->N, p->rank, p->scale, B + r, y.R)) {
                    error = "cannot read " + s.files[p->file];
                    clear();
                    return false;
                }

                r += p->rank;
            }
        }

        if (txt_in.R)
            last.clear();
        lora_n = n;
        return true;
    }

    // their weights into the workspace, where a decoder pass has overwritten them
    void lora_copy(vector<Piece>& r) {
        for (size_t a = 0, n = 16 << 20; !lora_up && a < lora_n; a += n) {
            const size_t b = std::min(n, lora_n - a);
            r.push_back({ K_COPY, -1, [=, this](cudaStream_t st) {
                CK(cudaMemcpyAsync(lw + lora_x + a, h_lora + a, b, cudaMemcpyHostToDevice, st));
            }, 1, -1, (uint32_t)b });
        }
        lora_up = true;
    }

    // y += B (A x) for rows of m's products
    void lora(const Mat& m, const float* x, float* y, int rows, cudaStream_t st) {
        for (int a = 0; m.R && a < rows; a += RA) {
            const int n = std::min(RA, rows - a);
            op_gemmf(m.lora, 2, x + (size_t)a * m.K, (float*)lw, n, m.R, m.K, 1, st);
            op_gemmb_add(m.lora + (size_t)m.R * m.K * 2, (const float*)lw, y + (size_t)a * m.N, n, m.N, m.R, st);
        }
    }

    // rows of x (K floats each) times m into y. have: the format q already holds x in (-1: none)
    void gemm(const Mat& m, const float* x, float* y, int rows, CuAct q, int& have, cudaStream_t st) {
        if (m.ftype() >= 0) {
            op_gemmf(m.p, m.ftype(), x, y, rows, m.N, m.K, 1, st);
        } else {
            if (have != cu_act(m.t->type))
                cu_quant(m.t->type, x, rows, m.K, q);
            have = cu_act(m.t->type);
            cu_gemm(m.t->type, m.p, m.t->nb1(), q, y, rows, m.N, m.K, CU_AUTO);
        }

        lora(m, x, y, rows, st);
    }

    void gemm(const Mat& m, const float* x, float* y, int rows, CuAct q, cudaStream_t st) {
        int have = -1;
        gemm(m, x, y, rows, q, have, st);
    }

    // the same for a few rows of a float matrix
    void gemv(const Mat& m, const float* x, float* y, int rows, cudaStream_t st) {
        op_gemvf(m.p, m.ftype(), x, y, rows, m.N, m.K, st);
        lora(m, x, y, rows, st);
    }

    // the latents' noise and the tokens' rotary embedding
    void start(const Task& t, vector<Piece>& r) {
        const int T = text_rows(t), I = image_rows(t), px = t.w / 16;
        if (t.noise.size() == (size_t)I * CH) {
            memcpy(h_lat, t.noise.data(), t.noise.size() * 4);
        } else {
            uint64_t s = t.seed;
            auto next = [&] {   // splitmix64, in (0, 1]
                uint64_t z = s += 0x9e3779b97f4a7c15;
                z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9;
                z = (z ^ z >> 27) * 0x94d049bb133111eb;
                return (((z ^ z >> 31) >> 11) + 1) * 0x1p-53;
            };
            for (int i = 0; i < I * CH; i += 2) {   // Box-Muller
                const double a = std::sqrt(-2 * std::log(next())), b = 6.283185307179586 * next();
                h_lat[i] = (float)(a * std::cos(b));
                h_lat[i + 1] = (float)(a * std::sin(b));
            }
        }

        const bool turn = rot_key[0] != T || rot_key[1] != t.w || rot_key[2] != t.h;
        if (turn) {   // positions (time, row, column, text), the image's at half a step a token; 16 pairs each, base 10000
            rot_key[0] = T;
            rot_key[1] = t.w;
            rot_key[2] = t.h;
            for (int i = 0; i < T + I; i++) {
                const int p = i - T;
                const float at[4] = { 0, p < 0 ? 0 : p / px * 0.5f, p < 0 ? 0 : p % px * 0.5f, p < 0 ? (float)i : 0 };
                for (int j = 0; j < 64; j++) {
                    const double a = at[j / 16] * std::pow(10000.0, -(j % 16) / 16.0);
                    h_rot[(size_t)i * 128 + 2 * j] = (float)std::cos(a);
                    h_rot[(size_t)i * 128 + 2 * j + 1] = (float)std::sin(a);
                }
            }
        }

        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
            CK(cudaMemcpyAsync(lat, h_lat, (size_t)I * CH * 4, cudaMemcpyHostToDevice, st));
            if (turn)
                CK(cudaMemcpyAsync(rot, h_rot, (size_t)(T + I) * 512, cudaMemcpyHostToDevice, st));
        } });
    }

    // the text encoder over the prompt, its features projected into ctx. The padding tokens are alike: they see the prompt but
    // not each other, at position 1, so one row stands for them
    void prompt(const Task& t, vector<Piece>& r) {
        const int real = (int)t.prompt.size(), T = text_rows(t), n = std::min(real + 1, T);
        last = t.prompt;
        const fbr::Tensor& te = enc.get("token_embd.weight");
        for (int i = 0; i < n; i++) {
            qfn::deq(te.type, te.row(i < real ? t.prompt[i] : PAD), TD, h_emb + (size_t)i * TD);
            for (int j = 0; j < 64; j++) {
                const double a = (i < real ? i : 1) * std::pow(5e6, -j / 64.0);
                h_trot[(size_t)i * 128 + 2 * j] = (float)std::cos(a);
                h_trot[(size_t)i * 128 + 2 * j + 1] = (float)std::sin(a);
            }
        }
        for (int i = 0; i < T; i++)
            h_row[i] = std::min(i, n - 1);

        int ran[2] = { -1, -1 };   // the pieces of the last two layers: each frees its slot
        for (int l = 0; l < TL; l++) {
            const TextLayer& y = tl[l];
            uint8_t* w = tw[l % 2];
            r.push_back({ K_COPY, l, [=, &y](cudaStream_t st) { CK(cudaMemcpyAsync(w, y.host, y.size, cudaMemcpyHostToDevice, st)); }, 1,
                          ran[l % 2], (uint32_t)y.size });
            ran[l % 2] = (int)r.size();
            r.push_back({ K_ITEXT, l, [=, this, &y](cudaStream_t st) {
                if (!l) {
                    CK(cudaMemcpyAsync(TX, h_emb, (size_t)n * TD * 4, cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(trot, h_trot, (size_t)n * 512, cudaMemcpyHostToDevice, st));
                }

                auto at = [&](Mat m) {
                    m.p = w + (size_t)m.p;
                    return m;
                };
                auto norm = [&](const float* p) { return (const float*)(w + (size_t)p); };
                float* up = TU + (size_t)n * TFF;
                int have = -1;
                op_rms(TX, TD, TN, TD, norm(y.ln1), 1, n, TD, 1e-6f, st);
                gemm(at(y.q), TN, TC, n, tact, have, st);
                op_head_norm(TC, norm(y.qn), trot, true, TQ, n, TH, st);
                gemm(at(y.k), TN, TC, n, tact, have, st);
                op_head_norm(TC, norm(y.kn), trot, true, TK, n, TKV, st);
                gemm(at(y.v), TN, TC, n, tact, have, st);
                op_head_norm(TC, nullptr, trot, true, TV, n, TKV, st);
                op_attn128(TQ, TK, TV, TC, 0, n, real, TH, TKV, true, st);
                gemm(at(y.o), TC, TN, n, tact, st);
                op_add(TX, TN, (size_t)n * TD, st);

                have = -1;
                op_rms(TX, TD, TN, TD, norm(y.ln2), 1, n, TD, 1e-6f, st);
                gemm(at(y.gate), TN, TU, n, tact, have, st);
                gemm(at(y.up), TN, up, n, tact, have, st);
                op_swiglu(TU, up, (size_t)n * TFF, st);
                gemm(at(y.down), TU, TN, n, tact, st);
                op_add(TX, TN, (size_t)n * TD, st);
                if ((l + 1) % TAP == 0)
                    CK(cudaMemcpy2DAsync(feat + (size_t)(l / TAP) * TD, (size_t)txt_in.K * 4, TX, TD * 4, TD * 4, n,
                                         cudaMemcpyDeviceToDevice, st));
            } });
        }

        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
            gemm(txt_in, feat, TU, n, tact, st);
            CK(cudaMemcpyAsync(trot, h_row, T * 4, cudaMemcpyHostToDevice, st));
            op_gather_idx(TU, D, (const int*)trot, T, ctx, st);
        } });
    }

    // rows r0 .. r1 - 1 through a block, attending to each other: the projections and the MLP by RM rows, the attention by RA
    // queries. mi, mt: the modulations of the image's rows and of the text's (the first T)
    void block(const Block& y, int layer, int r0, int r1, int T, const float* mi, const float* mt, vector<Piece>& r) {
        for (int a = r0; a < r1; a += RM) {
            const int b = std::min(a + RM, r1), n = b - a;
            r.push_back({ K_DENOISE, layer, [=, this, &y](cudaStream_t st) {
                const float* turn = rot + (size_t)a * 128;
                const size_t o = (size_t)a * D * 2;
                int have = -1;
                op_adaln(X, mi, mt, T, Hn, a, b, D, st);
                gemm(y.q, Hn, C, n, act, have, st);
                op_head_norm(C, y.qn, turn, false, (uint8_t*)Q + o, n, H, st);
                gemm(y.k, Hn, C, n, act, have, st);
                op_head_norm(C, y.kn, turn, false, (uint8_t*)K + o, n, H, st);
                gemm(y.v, Hn, C, n, act, have, st);
                op_head_norm(C, nullptr, turn, false, (uint8_t*)V + o, n, H, st);
                gemm(y.in, Hn, U, n, act, have, st);
                op_swiglu_halves(U, G, n, FF, st);
                gemm(y.down, G, C, n, act, st);
                op_add_gated(X, C, mi, mt, T, a, b, D, st);
            } });
        }

        const size_t o = (size_t)r0 * D * 2;
        for (int a = r0; a < r1; a += RA) {
            const int b = std::min(a + RA, r1);
            r.push_back({ K_DENOISE, layer, [=, this, &y](cudaStream_t st) {
                op_attn128((uint8_t*)Q + o, (uint8_t*)K + o, (uint8_t*)V + o, C, a - r0, b - r0, r1 - r0, H, H, false, st);
                gemm(y.o, C, Hn, b - a, act, st);
                op_add_gated(X, Hn, mi, mt, T, a, b, D, st);
            } });
        }
    }

    void step(const Task& t, int i, vector<Piece>& r) {
        const int T = text_rows(t), I = image_rows(t), n = T + I;
        const float s0 = sigma(t, i), s1 = sigma(t, i + 1);
        const float at[3] = { s0 * 1000, 0, s1 * 1000 };
        for (int k = 0; k < 3; k++)
            for (int j = 0; j < 128; j++) {
                const double a = at[k] * std::exp(-std::log(10000.0) * j / 128);
                h_time[k * 256 + j] = (float)std::cos(a);
                h_time[k * 256 + 128 + j] = (float)std::sin(a);
            }

        r.push_back({ K_DENOISE, -1, [=, this](cudaStream_t st) {
            // rows of 256: time t, 0, t'; then their embeddings, and those of the image and the text (the first two plus the last)
            float *in = temb, *hid = temb + D, *e = temb + 4 * D, *rf = temb + 6 * D;
            CK(cudaMemcpyAsync(in, h_time, 3 * 256 * 4, cudaMemcpyHostToDevice, st));
            gemv(time1, in, hid, 2, st);
            gemv(ref1, in + 512, hid + 2 * D, 1, st);
            op_silu_scale(hid, 3 * D, 1, st);
            gemv(time2, hid, e, 2, st);
            gemv(ref2, hid + 2 * D, rf, 1, st);
            for (int k = 0; k < 2; k++) {
                float* x = e + k * D;
                op_add(x, rf, D, st);
                op_silu_scale(x, D, 1, st);
                gemv(mod_e[k], x, mode[k], 1, st);
                gemv(mod_s[k], x, mods[k], 1, st);
            }
            gemv(mod_f, e, modf, 1, st);

            op_copy(X, ctx, (size_t)T * D, st);
            op_gemmf(emb.p, emb.ftype(), lat, X + (size_t)T * D, I, D, CH, 1, st);
            lora(emb, lat, X + (size_t)T * D, I, st);
        } });

        for (int l = 0; l < NM; l++)
            block(txt[l], l, 0, T, T, mode[0], mode[1], r);
        for (int l = 0; l < NM; l++)
            block(image[l], NM + l, T, n, T, mode[0], mode[1], r);
        for (int l = 0; l < NS; l++)
            block(joint[l], 2 * NM + l, 0, n, T, mods[0], mods[1], r);

        r.push_back({ K_DENOISE, -1, [=, this](cudaStream_t st) {
            for (int a = T; a < n; a += RA) {
                const int b = std::min(a + RA, n);
                op_adaln(X, modf, modf, 0, Hn, a, b, D, st);
                op_gemmf(out.p, out.ftype(), Hn, vel + (size_t)(a - T) * CH, b - a, CH, D, 1, st);
                lora(out, Hn, vel + (size_t)(a - T) * CH, b - a, st);
            }
            op_axpy(lat, vel, s1 - s0, (size_t)I * CH, st);
        } });
    }

    // ---- the decoder

    // rows of a strip: about 20 G multiplications, its input and its output within STRIP
    static int strip(const Conv& c, int w) {
        const int64_t mul = 20000000000ll / ((int64_t)c.ks * c.ks * c.ci * c.co * w);
        const int64_t mem = (int64_t)(STRIP / ((size_t)w * std::max(c.ci, c.co) * 2)) - 2;
        return (int)std::max<int64_t>(1, std::min(mul, mem));
    }

    // y = (add: +=) c(SiLU(n(x))) in strips
    void norm_conv(const Norm& n, const Conv& c, uint8_t* x, uint8_t* y, int h, int w, bool add, int layer, vector<Piece>& r) {
        r.push_back({ K_DECODE, layer, [=, this, &n](cudaStream_t st) { op_gn_stat(x, (size_t)h * w, n.c, part, stat, st); } });
        for (int a = 0, k = strip(c, w); a < h; a += k) {
            const int b = std::min(a + k, h), i = std::max(a - 1, 0), j = std::min(b + 1, h);
            const size_t row = (size_t)w * n.c * 2;
            r.push_back({ K_DECODE, layer, [=, this, &n, &c](cudaStream_t st) {
                op_gn(x + i * row, S, stat, n.w, n.b, (size_t)(j - i) * w * n.c, n.c, true, st);
                op_conv(S - i * row, c.w, c.b, y, a, b, h, w, c.ci, c.co, c.ks, false, add, st);
            } });
        }
    }

    // x through a residual block in place, o its hidden layer
    void resnet(const Res& m, uint8_t* x, uint8_t* o, int h, int w, int layer, vector<Piece>& r) {
        norm_conv(m.n1, m.c1, x, o, h, w, false, layer, r);
        if (m.cut.ci)
            for (int a = 0, k = strip(m.cut, w); a < h; a += k) {
                const int b = std::min(a + k, h);
                const size_t row = (size_t)w * m.cut.co * 2;
                r.push_back({ K_DECODE, layer, [=, this, &m](cudaStream_t st) {   // narrower rows never pass the rows to read
                    op_conv(x, m.cut.w, m.cut.b, S - a * row, a, b, h, w, m.cut.ci, m.cut.co, 1, false, false, st);
                    CK(cudaMemcpyAsync(x + a * row, S, (b - a) * row, cudaMemcpyDeviceToDevice, st));
                } });
            }
        norm_conv(m.n2, m.c2, o, x, h, w, true, layer, r);
    }

    // x += self-attention of the image's n pixels, one head of 512, a few rows of pixels at a time: the n x n products are
    // op_hgemm's
    void attention(uint8_t* x, uint8_t* o, int h, int w, vector<Piece>& r) {
        const int c = 512, n = h * w, np = (n + 63) / 64 * 64;
        const size_t len = (size_t)np * c * 2;
        uint8_t *nx = o, *q = o + len, *k = q + len, *v = k + len, *vt = v + len, *p = vt + len;
        r.push_back({ K_DECODE, 1, [=, this](cudaStream_t st) {
            CK(cudaMemsetAsync(zero, 0, (size_t)np * 4, st));
            CK(cudaMemsetAsync(q, 0, 3 * len, st));
            op_gn_stat(x, n, c, part, stat, st);
            op_gn(x, nx, stat, attn_n.w, attn_n.b, (size_t)n * c, c, false, st);
            uint8_t* to[] = { q, k, v };
            for (int i = 0; i < 3; i++)
                op_conv(nx, attn[i].w, attn[i].b, to[i], 0, h, h, w, c, c, 1, false, false, st);
            op_transpose(v, vt, np, c, st);
        } });

        const int step = std::max(1, std::min(1024, (1 << 24) / np) / w);
        float* s = (float*)(p + (size_t)step * w * np * 2);
        for (int a = 0; a < h; a += step) {
            const int b = std::min(a + step, h), m = (b - a) * w;
            const size_t at = (size_t)a * w * c * 2;
            r.push_back({ K_DECODE, 1, [=, this](cudaStream_t st) {
                op_hgemm(q + at, k, zero, s, m, np, c, 0, 0, st);
                op_softmax_rows(s, p, psum, m, n, np, 1.f / std::sqrt((float)c), st);
                op_hgemm(p, vt, zero, s, m, c, np, 0, 0, st);
                op_div_rows(s, psum, S, m, c, st);
                op_conv(S - at, attn[3].w, attn[3].b, x, a, b, h, w, c, c, 1, false, true, st);
            } });
        }
    }

    // the latents at noise level s (a preview's: their estimate without it) to pixels in h_rgb
    void decode(const Task& t, float s, vector<Piece>& r) {
        const int I = image_rows(t);
        int h = t.h / 8, w = t.w / 8;
        uint8_t *x = B, *o = A;
        r.push_back({ K_DECODE, 0, [=, this](cudaStream_t st) {
            op_copy((float*)o, lat, (size_t)I * CH, st);
            op_axpy((float*)o, vel, -s, (size_t)I * CH, st);
            op_unpatch((const float*)o, lat_mean, lat_sd, S, h, w, st);
            op_conv(S, pq.w, pq.b, S2, 0, h, h, w, pq.ci, pq.co, 1, false, false, st);
            op_conv(S2, conv_in.w, conv_in.b, x, 0, h, h, w, conv_in.ci, conv_in.co, 3, false, false, st);
        } });

        resnet(mid[0], x, o, h, w, 1, r);
        attention(x, o, h, w, r);
        resnet(mid[1], x, o, h, w, 1, r);
        for (int u = 0; u < 4; u++) {
            for (int i = 0; i < 3; i++)
                resnet(ups[u][i], x, o, h, w, 2 + u, r);
            if (u == 3)
                break;

            h *= 2;
            w *= 2;
            const Conv& c = upc[u];
            for (int a = 0, k = strip(c, w); a < h; a += k) {
                const int b = std::min(a + k, h);
                r.push_back({ K_DECODE, 2 + u, [=, &c](cudaStream_t st) {
                    op_conv(x, c.w, c.b, o, a, b, h, w, c.ci, c.co, 3, true, false, st);
                } });
            }

            std::swap(x, o);
        }

        const Norm& n = norm_out;
        r.push_back({ K_DECODE, 6, [=, this, &n](cudaStream_t st) { op_gn_stat(x, (size_t)h * w, n.c, part, stat, st); } });
        for (int a = 0, k = strip(conv_out, w); a < h; a += k) {
            const int b = std::min(a + k, h), i = std::max(a - 1, 0), j = std::min(b + 1, h);
            const size_t row = (size_t)w * n.c * 2, to = (size_t)w * conv_out.co * 2;
            r.push_back({ K_DECODE, 6, [=, this, &n](cudaStream_t st) {
                op_gn(x + i * row, S, stat, n.w, n.b, (size_t)(j - i) * w * n.c, n.c, true, st);
                op_conv(S - i * row, conv_out.w, conv_out.b, S2 - a * to, a, b, h, w, conv_out.ci, conv_out.co, 3, false, false, st);
                op_rgb(S2, conv_out.co, rgb + (size_t)a * w * 3, (size_t)(b - a) * w, st);
            } });
        }

        r.push_back({ K_DECODE, 6, [=, this](cudaStream_t st) {
            CK(cudaMemcpyAsync(h_rgb, rgb, (size_t)h * w * 3, cudaMemcpyDeviceToHost, st));
        } });
    }
};

}   // namespace flux
