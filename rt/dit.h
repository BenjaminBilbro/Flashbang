#pragma once
// What the image transformers share (FLUX 3's rt/flux.h, MOSS's rt/moss.h): weight matrices and the LoRAs that change them,
// the latents' noise, and the FLUX.2 VAE's decoder, which turns latent tokens (16 x 16 pixels, 128 channels) into pixels.
// LoRAs stay in pinned host memory, and are copied into what the decoder has of the workspace and the other parts do not,
// for the steps until it runs: each product of a matrix they change adds B (A x).
#include "../src/std.h"
#include <cmath>
#include "../cuda/fbcu.h"
#include "flux_ops.h"
#include "image.h"
#include "model.h"
#include "ops.h"
#include "qfn.h"

namespace dit {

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
    static constexpr int CH = 128;              // a latent token's channels
    static constexpr int RA = 1024;             // queries of a piece's attention; rows of a LoRA's products
    static constexpr size_t STRIP = 32 << 20;   // bytes of the decoder's normalized strip of an image

    fbr::Model vae;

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

    Conv pq, conv_in, conv_out, attn[4];   // attn: q, k, v, output
    Norm attn_n, norm_out;
    Res mid[2], ups[4][3];   // ups: from the smallest image
    Conv upc[3];
    float *lat_mean, *lat_sd;

    float* lat;     // [tokens][CH]: the latents
    float* vel;     // the last step's velocity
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

    // the decoder's workspace: A and B in turn the image and its residual's hidden layer, S the normalized strip, S2 a strip's output
    uint8_t *A, *B, *S, *S2;
    float *part, *stat, *zero, *psum;

    float* h_lat;   // pinned
    uint8_t* h_rgb;
    bool pic = false;

    int tokens() const { return (max_px + 255) / 256; }

    virtual vector<Mat*> mats() = 0;   // the transformer's, those LoRAs may change
    virtual void lora_prompt() {}      // the LoRAs in force change: forget a prompt whose rows they change

    const uint8_t* picture(const Task&) override { return pic ? h_rgb : nullptr; }

    // whether a preview follows the first i steps
    static bool preview(const Task& t, int i) {
        for (int k = 1; k <= t.previews; k++)
            if (i == t.steps * k / (t.previews + 1))
                return true;
        return false;
    }

    bool load_vae(const string& package, bool direct) {
        if (!vae.load(package + "#vae.manifest.txt", false, direct))
            return false;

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

    // the decoder's weights, the latents and the picture from dv(bytes, label)
    template <class F> void vae_buffers(F dv) {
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

        lat = (float*)dv((size_t)tokens() * CH * 4, "image workspace");
        vel = (float*)dv((size_t)tokens() * CH * 4, "image workspace");
        rgb = dv((size_t)tokens() * 256 * 3, "image workspace");
    }

    // the decoder's layout of the workspace from base, after the others that end at top, with the LoRAs' place in it after
    // the first ones' tops; d(bytes) takes from used
    template <class F> void vae_layout(F d, size_t& used, size_t& top, uint8_t* base) {
        const size_t px = (size_t)tokens() * 256;
        used = top;
        lw = d(lora_min);
        const size_t before = lw - base;
        used = 0;
        A = d(px * 512);
        B = d(px * 256);
        S = d(STRIP);
        S2 = d(STRIP);
        part = (float*)d((px / 1024 * 64 + 64) * 4);
        stat = (float*)d(64 * 4);
        psum = (float*)d(1024 * 4);
        zero = (float*)d((px / 64 + 64) * 4);
        lw_size = top - before;
    }

    template <class F> void vae_host(F dv) {
        h_lat = (float*)dv((size_t)tokens() * CH * 4);
        h_rgb = dv((size_t)tokens() * 256 * 3);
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

    // the decoder's weights to the GPU (dev current)
    void place_vae() {
        auto up = [&](void* dst, const void* src, size_t n) { CK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); };
        auto upt = [&](void* dst, const fbr::Tensor& t) {
            const auto b = read(t);
            up(dst, b.data(), b.size());
        };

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

    // the initial latents of n values in h_lat: the task's, or its seed's
    void noise(const Task& t, int n) {
        if (t.noise.size() == (size_t)n) {
            memcpy(h_lat, t.noise.data(), t.noise.size() * 4);
            return;
        }

        uint64_t s = t.seed;
        auto next = [&] {   // splitmix64, in (0, 1]
            uint64_t z = s += 0x9e3779b97f4a7c15;
            z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9;
            z = (z ^ z >> 27) * 0x94d049bb133111eb;
            return (((z ^ z >> 31) >> 11) + 1) * 0x1p-53;
        };
        for (int i = 0; i < n; i += 2) {   // Box-Muller
            const double a = std::sqrt(-2 * std::log(next())), b = 6.283185307179586 * next();
            h_lat[i] = (float)(a * std::cos(b));
            h_lat[i + 1] = (float)(a * std::sin(b));
        }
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
            lora_prompt();
            for (Mat* m : mats())
                m->R = 0;
            lora_n = 0;
            lora_up = false;
            distilled = 0;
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

        lora_prompt();
        lora_n = n;
        distilled = s.steps;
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

    // the I latent tokens at noise level s (a preview's: their estimate without it) to pixels in h_rgb
    void decode(int I, int pw, int ph, float s, vector<Piece>& r) {
        int h = ph / 8, w = pw / 8;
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

}   // namespace dit
