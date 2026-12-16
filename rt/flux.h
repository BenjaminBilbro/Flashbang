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
// parts share (the decoder and the LoRAs: rt/dit.h).
#include "dit.h"

namespace flux {

using dit::Mat;
using img::Piece;
using img::Task;

struct Model : dit::Model {
    // the transformer
    static constexpr int D = 3072, H = 24, FF = 9216;
    static constexpr int NM = 5, NS = 28;   // blocks of one kind of token, joint blocks
    static constexpr int TPAD = 80;         // the prompt is padded to a multiple of this

    // the text encoder: its first TL layers, a feature after every TAP-th
    static constexpr int TD = 2560, TH = 32, TKV = 8, TFF = 9728, TL = 32, TAP = 4;
    static constexpr int PAD = 151643;   // its padding token

    // a piece's size: RM rows of the projections and the MLP, RA queries
    static constexpr int RM = 512;

    fbr::Model dit, enc;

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

    vector<Block> txt, image, joint;
    Mat emb, txt_in, time1, time2, ref1, ref2, mod_f, out;
    Mat mod_e[2], mod_s[2];   // the modulations of the first blocks and the joint ones: image, text
    vector<TextLayer> tl;
    size_t slot = 0;   // the largest text layer

    // device state between the phases
    float* ctx;   // [max_text][D]: the prompt, projected
    float* rot;   // [max_text + tokens][128]: (cos, sin) of the tokens' rotary embedding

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

    // pinned host memory
    float *h_emb, *h_rot, *h_trot, *h_time;
    int* h_row;

    vector<int> last;      // the prompt ctx holds
    int rot_key[3] = {};   // the text length and image size rot holds

    bool load(const string& package, bool direct) override {
        if (!dit.load(package, false, direct) || !enc.load(package + "#encoder.manifest.txt", false, direct) || !load_vae(package, direct))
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

        return true;
    }

    vector<Mat*> mats() override {
        vector<Mat*> r{ &emb, &txt_in, &time1, &time2, &ref1, &ref2, &mod_e[0], &mod_e[1], &mod_s[0], &mod_s[1], &mod_f, &out };
        for (auto* v : { &txt, &image, &joint })
            for (Block& b : *v)
                for (Mat* m : { &b.q, &b.k, &b.v, &b.o, &b.in, &b.down })
                    r.push_back(m);
        return r;
    }

    void lora_prompt() override {
        if (txt_in.R)   // the prompt's rows have its LoRA
            last.clear();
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
        vae_buffers(dv);

        const size_t nt = max_text, n = nt + tokens();
        ctx = (float*)dv(nt * D * 4, "image workspace");
        rot = (float*)dv(n * 512, "image workspace");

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
        h_time = (float*)dv(3 * 256 * 4);
        h_row = (int*)dv(nt * 4);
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
        place_vae();
    }

    // ---- an image

    static int text_rows(const Task& t) { return ((int)t.prompt.size() + TPAD - 1) / TPAD * TPAD; }
    static int image_rows(const Task& t) { return t.w / 16 * (t.h / 16); }

    // the noise level before step i: from 1 to 0
    static float sigma(const Task& t, int i) {
        const float s = t.from * (1.f - (float)i / t.steps);
        return 6.93f * s / (1 + 5.93f * s);
    }

    int phases(const Task& t) override { return t.steps + 1; }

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

    // the latents' noise and the tokens' rotary embedding
    void start(const Task& t, vector<Piece>& r) {
        const int T = text_rows(t), I = image_rows(t), px = t.w / 16;
        noise(t, I * CH);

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

    void decode(const Task& t, float s, vector<Piece>& r) { dit::Model::decode(image_rows(t), t.w, t.h, s, r); }
};

}   // namespace flux
