#pragma once
// Mistral 5 Nano's vision encoder (Mistral's Pixtral-style ViT, the vision GGUF of tool/m5n_pack.py, f16): an RMSNorm
// (ln_pre) over the 14 x 14 patches' embeddings, then 30 pre-norm blocks of 2048 (RMSNorm; 16 heads of 128 with a 2-D
// rotary embedding, no position embeddings; a SwiGLU of 6144), all patches of the image attending to each other; then
// an RMSNorm per patch, 2 x 2 patches merged (a linear layer of 4 x 2048 -> 2048) and the adapter (a GELU MLP to the text
// model's 3072). No biases. An image with sides of multiples of 28 (1540 at most) of wt x ht merged tokens is ([IMG] x wt
// [IMG_BREAK]) x ht in the prompt, the last [IMG_BREAK] an [IMG_END]: Task.emb holds that whole block, its [IMG_BREAK] and
// [IMG_END] rows the text model's embeddings of those tokens (in the GGUF), so the text model reads each of its positions
// in place of its tokens. Same interface as vis::Encoder (rt/vision.h); its kernels are rt/m5n_vision.cu's, with
// rt/flux.cu's attention.
#include "ops.h"
#include "flux_ops.h"

// ---- f16 activations, f32 sums and residual; rows of 2048
// an RGB image (h x w x 3 bytes, sides multiples of 28) as f16 rows of 14 x 14 patches in merge order (the 2 x 2 blocks
// row-major, each block's patches row-major): [3][14][14] values (v / 255 - mean) / sd per channel, zeros to 608
void m5n_vis_patches(const uint8_t* img, int h, int w, const float* mean, const float* sd, void* out, cudaStream_t st);
// y (f16) = x / rms(x) * w
void m5n_vis_rms(const float* x, const float* w, void* y, int rows, float eps, cudaStream_t st);
// h = silu(g) u s of f16 rows [gate 6144 | up 6144] into rows of 6144
void m5n_vis_swiglu(const void* gu, void* h, int rows, float s, cudaStream_t st);
// n f16 values times s, in place
void m5n_vis_scale(void* p, size_t n, float s, cudaStream_t st);
// the 2-D rotary embedding of q's n rows, then k's n rows (f16, 16 heads of 128; n patches in merge order, px a row):
// pair (2i, 2i + 1) of a head turns by the patch's row times theta^(-2i / 64) for i < 32, by its column times
// theta^(-(2 (i - 32) + 1) / 64) after
void m5n_vis_rope(void* qk, int n, int px, float theta, cudaStream_t st);

#ifndef __CUDACC__
#include "vision.h"

namespace m5n {

struct Vision {
    // CELL: a merged token's side; PK: a patch's 588 values padded
    static constexpr int PATCH = 14, CELL = 28, D = 2048, HEADS = 16, HD = 128, FF = 6144, PK = 608;
    // the SwiGLU's output is kept in f16 divided by FS, the down matrices times FS: its largest values (the last block's,
    // over 6e4 with some images) come near f16's limit
    static constexpr float FS = 64.f;
    int nout = 3072;   // the text model's width (the adapter's)
    int dev = 0;
    bool cpu_mode = false;   // RAM-offloaded CPU vision encoder (0 MiB GPU VRAM, lazy-loaded on first image)
    int max_tok = 1024;      // the largest image, in merged tokens (sizes the workspace)
    int nl = 0;
    int side = 1540;   // an image's sides at most
    float eps = 1e-5f;
    float theta = 10000.f;
    static constexpr float mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };   // the pixels' normalization (CLIP's)
    static constexpr float sd[3] = { 0.26862954f, 0.26130258f, 0.27577711f };
    fbr::Model m;

    struct Layer {
        void *qkv, *o, *gu, *down;   // f16 [N][K]; qkv: [q | k | v], gu: [gate | up]
        float *ln1, *ln2;
    };

    vector<Layer> L;
    void* pe;                 // the patch embedding, f16 [D][PK]
    float* pre;               // ln_pre
    float* mmn;               // the RMSNorm before the merge
    void* mrg;                // the 2 x 2 merge: f16 [D][4 D], a patch's D columns after another's in merge order
    void *w1, *w2;            // the adapter, f16
    float* zero;              // a zero bias (op_hgemm adds one)
    vector<float> brk, end;   // the [IMG_BREAK] and [IMG_END] rows

    // RAM-offloaded weights (lazy-loaded once on first image when cpu_mode == true; 0 MiB permanent VRAM)
    static constexpr int PK_CPU = 640;   // PK padded to a multiple of 64 for AVX2 cpug::gemm
    struct CpuLayer {
        vector<uint16_t> qkv, o, gu, down;
        vector<float> ln1, ln2;
    };
    vector<CpuLayer> cL;
    vector<uint16_t> cpe, gpe, cmrg, cw1, cw2;
    vector<float> cpre, cmmn;
    std::once_flag cpu_loaded;
    std::mutex cpu_mu;
    uint8_t* scratch_ptr = nullptr;   // borrowed idle wave scratch on GPU `dev` for streaming RAM -> GPU vision
    size_t scratch_len = 0;

    void set_scratch(uint8_t* p, size_t n) {
        scratch_ptr = p;
        scratch_len = n;
    }

    static size_t al256(size_t n) { return (n + 255) & ~size_t(255); }

    size_t stream_need(int n, int T, size_t rgb_bytes) const {
        const size_t sz_X = al256(std::max((size_t)n * D, (size_t)T * nout) * 4);
        const size_t sz_Hn = al256((size_t)n * D * 2);
        const size_t sz_QKV = al256(std::max({ (size_t)n * 3 * D, (size_t)n * FF, (size_t)n * PK, (size_t)T * D }) * 2);
        const size_t sz_GU = al256(std::max({ (size_t)n * 2 * FF * 2, (size_t)n * D * 4, rgb_bytes, (size_t)T * nout * 2 }));
        const size_t sz_zero = al256((size_t)std::max(2 * FF, nout) * 4);
        const size_t sz_ln = al256((size_t)2 * D * 4);
        const size_t sz_w = al256(std::max({ (size_t)2 * FF * D, (size_t)D * 4 * D, (size_t)nout * nout }) * 2);
        return sz_X + sz_Hn + sz_QKV + sz_GU + sz_zero + sz_ln + sz_w;
    }

    size_t stream_bytes() const {
        const int n = max_tok * 4;
        return stream_need(n, max_tok, (size_t)n * PATCH * PATCH * 3) + (1u << 20);
    }

    // workspace for max_tok tokens (4 patches each); the merge and adapter reuse it (below)
    uint8_t* img;   // the image
    void* pt;       // patch rows
    float* X;       // the residual; at the end, the output rows (nout)
    void* Hn;       // a normed copy (D), the attention's output as f16
    void* QKV;      // q, k and v, n rows of D each; the merged rows (D)
    void* GU;       // [gate | up] (2 FF); the attention's output (f32)
    void* U;        // FF; the adapter's hidden rows (nout)

    // a request's image: nx = (w / 28 + 1) x (h / 28) tokens (ny 1) of a w x h image, each row of merged tokens and a break
    bool valid(int nx, int ny, int w, int h) const {
        const int wt = w / CELL, ht = h / CELL;
        return ny == 1 && w > 0 && h > 0 && w % CELL == 0 && h % CELL == 0 && w <= side && h <= side && wt * ht <= max_tok &&
               nx == (wt + 1) * ht;
    }

    bool load(const string& manifest, bool direct) {
        if (!m.load(manifest, false, direct) || !m.hp.count("clip.vision.block_count"))
            return false;

        nl = (int)m.hpi("clip.vision.block_count");
        nout = (int)m.hpi("clip.vision.projection_dim");
        side = (int)m.hpi("clip.vision.image_size");
        theta = (float)m.hpf("clip.vision.rope_theta");
        return m.find("mm.img_break") != nullptr;
    }

    template <class F> void buffers(F dv) {
        auto f = [&](size_t n, const char* l) { return (float*)dv(n * 4, l); };
        auto h = [&](size_t n, const char* l) { return (void*)dv(n * 2, l); };
        L.resize(nl);
        for (Layer& y : L) {
            y.qkv = h((size_t)3 * D * D, "vision weights");
            y.o = h((size_t)D * D, "vision weights");
            y.gu = h((size_t)2 * FF * D, "vision weights");
            y.down = h((size_t)D * FF, "vision weights");
            y.ln1 = f(D, "vision weights");
            y.ln2 = f(D, "vision weights");
        }

        pe = h((size_t)D * PK, "vision weights");
        pre = f(D, "vision weights");
        mmn = f(D, "vision weights");
        mrg = h((size_t)D * 4 * D, "vision weights");
        w1 = h((size_t)nout * D, "vision weights");
        w2 = h((size_t)nout * nout, "vision weights");
        zero = f(std::max(2 * FF, nout), "vision weights");
        const size_t n = (size_t)max_tok * 4, nt = max_tok;
        img = (uint8_t*)dv(n * PATCH * PATCH * 3, "vision workspace");
        pt = h(n * PK, "vision workspace");
        X = f(std::max(n * D, nt * nout), "vision workspace");
        Hn = h(n * D, "vision workspace");
        QKV = h(n * 3 * D, "vision workspace");
        GU = h(n * 2 * FF, "vision workspace");
        U = h(std::max(n * FF, nt * nout), "vision workspace");
    }

    size_t bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c + 255) / 256 * 256;
            return (uint8_t*)nullptr;
        });

        return n + (1u << 20);
    }

    vector<uint8_t> read(const string& name, size_t bytes) {
        const fbr::Tensor& t = m.get(name);
        vector<uint8_t> b(t.size);
        if (t.size != bytes || !t.read(0, t.size, b.data())) {
            fprintf(stderr, "%s: cannot read %zu bytes of %s\n", t.path.c_str(), bytes, name.c_str());
            exit(1);
        }

        return b;
    }

    // the buffers from space sp, the weights into them
    void place(Space* sp) {
        heap::Scope scope(heap::Vision);
        buffers([&](size_t n, const char* l) {
            uint8_t* p = sp->alloc(n, l);
            if (!p) {
                fprintf(stderr, "%s: out of space for %s\n", sp->name.c_str(), l);
                exit(1);
            }

            return p;
        });

        CK(cudaSetDevice(dev));
        auto up = [&](void* dst, const string& name, size_t n, size_t es) {   // n values of es bytes
            const vector<uint8_t> b(read(name, n * es));
            CK(cudaMemcpy(dst, b.data(), b.size(), cudaMemcpyHostToDevice));
        };
        for (int l = 0; l < nl; l++) {
            const string b = "v.blk." + to_string(l) + ".";
            Layer& y = L[l];
            const char* qkv[] = { "attn_q.weight", "attn_k.weight", "attn_v.weight" };
            for (int i = 0; i < 3; i++)
                up((uint16_t*)y.qkv + (size_t)i * D * D, b + qkv[i], (size_t)D * D, 2);
            up(y.o, b + "attn_out.weight", (size_t)D * D, 2);
            up(y.gu, b + "ffn_gate.weight", (size_t)FF * D, 2);
            up((uint16_t*)y.gu + (size_t)FF * D, b + "ffn_up.weight", (size_t)FF * D, 2);
            up(y.down, b + "ffn_down.weight", (size_t)D * FF, 2);
            m5n_vis_scale(y.down, (size_t)D * FF, FS, 0);
            up(y.ln1, b + "ln1.weight", D, 4);
            up(y.ln2, b + "ln2.weight", D, 4);
        }

        const int K = 3 * PATCH * PATCH;
        {   // the patch embedding (the convolution's [D][3][14][14]) zero padded to PK
            const vector<uint8_t> w(read("v.patch_embd.weight", (size_t)D * K * 2));
            vector<uint16_t> p((size_t)D * PK, 0);
            for (int r = 0; r < D; r++)
                memcpy(&p[(size_t)r * PK], &w[(size_t)r * K * 2], K * 2);
            CK(cudaMemcpy(pe, p.data(), p.size() * 2, cudaMemcpyHostToDevice));
        }

        {   // the merge ([D][D channels][2 x 2], F.unfold's order) as a matrix over 4 patches' rows: [D][2 x 2][D]
            const vector<uint8_t> w(read("mm.merge.weight", (size_t)D * 4 * D * 2));
            const uint16_t* a = (const uint16_t*)w.data();
            vector<uint16_t> r((size_t)D * 4 * D);
            for (size_t o = 0; o < D; o++)
                for (int c = 0; c < D; c++)
                    for (int k = 0; k < 4; k++)
                        r[(o * 4 + k) * D + c] = a[(o * D + c) * 4 + k];
            CK(cudaMemcpy(mrg, r.data(), r.size() * 2, cudaMemcpyHostToDevice));
        }

        up(pre, "v.pre_ln.weight", D, 4);
        up(mmn, "v.mm_norm.weight", D, 4);
        up(w1, "mm.1.weight", (size_t)nout * D, 2);
        up(w2, "mm.2.weight", (size_t)nout * nout, 2);
        CK(cudaMemset(zero, 0, (size_t)std::max(2 * FF, nout) * 4));
        auto row = [&](const char* n) {
            const vector<uint8_t> b = read(n, (size_t)nout * 4);
            return vector<float>((const float*)b.data(), (const float*)b.data() + nout);
        };
        brk = row("mm.img_break");
        end = row("mm.img_end");
        CK(cudaDeviceSynchronize());
    }

    // lazy-load fp16 vision weights into normal pageable RAM (0 MiB GPU VRAM)
    void ensure_cpu_loaded() {
        std::call_once(cpu_loaded, [&] {
            heap::Scope scope(heap::Vision);
            const double t0 = now_ns() / 1e9;
            auto rf16 = [&](const string& name, size_t n) {
                const vector<uint8_t> b = read(name, n * 2);
                vector<uint16_t> v(n);
                memcpy(v.data(), b.data(), n * 2);
                return v;
            };
            auto rf32 = [&](const string& name, size_t n) {
                const vector<uint8_t> b = read(name, n * 4);
                vector<float> v(n);
                memcpy(v.data(), b.data(), n * 4);
                return v;
            };
            cL.resize(nl);
            for (int l = 0; l < nl; l++) {
                const string b = "v.blk." + to_string(l) + ".";
                CpuLayer& y = cL[l];
                y.qkv.resize((size_t)3 * D * D);
                const char* qkv[] = { "attn_q.weight", "attn_k.weight", "attn_v.weight" };
                for (int i = 0; i < 3; i++) {
                    const vector<uint8_t> tmp = read(b + qkv[i], (size_t)D * D * 2);
                    memcpy(y.qkv.data() + (size_t)i * D * D, tmp.data(), tmp.size());
                }
                y.o = rf16(b + "attn_out.weight", (size_t)D * D);
                y.gu.resize((size_t)2 * FF * D);
                {
                    const vector<uint8_t> tg = read(b + "ffn_gate.weight", (size_t)FF * D * 2);
                    const vector<uint8_t> tu = read(b + "ffn_up.weight", (size_t)FF * D * 2);
                    memcpy(y.gu.data(), tg.data(), tg.size());
                    memcpy(y.gu.data() + (size_t)FF * D, tu.data(), tu.size());
                }
                y.down = rf16(b + "ffn_down.weight", (size_t)D * FF);
                y.ln1 = rf32(b + "ln1.weight", D);
                y.ln2 = rf32(b + "ln2.weight", D);
            }
            const int K = 3 * PATCH * PATCH;
            {
                const vector<uint8_t> w = read("v.patch_embd.weight", (size_t)D * K * 2);
                cpe.assign((size_t)D * PK_CPU, 0);
                gpe.assign((size_t)D * PK, 0);
                for (int r = 0; r < D; r++) {
                    memcpy(&cpe[(size_t)r * PK_CPU], &w[(size_t)r * K * 2], K * 2);
                    memcpy(&gpe[(size_t)r * PK], &w[(size_t)r * K * 2], K * 2);
                }
            }
            {
                const vector<uint8_t> w = read("mm.merge.weight", (size_t)D * 4 * D * 2);
                const uint16_t* a = (const uint16_t*)w.data();
                cmrg.resize((size_t)D * 4 * D);
                for (size_t o = 0; o < D; o++)
                    for (int c = 0; c < D; c++)
                        for (int k = 0; k < 4; k++)
                            cmrg[(o * 4 + k) * D + c] = a[(o * D + c) * 4 + k];
            }
            cpre = rf32("v.pre_ln.weight", D);
            cmmn = rf32("v.mm_norm.weight", D);
            cw1 = rf16("mm.1.weight", (size_t)nout * D);
            cw2 = rf16("mm.2.weight", (size_t)nout * nout);
            brk = rf32("mm.img_break", nout);
            end = rf32("mm.img_end", nout);
            printf("vision (RAM): loaded %d layers into pageable RAM in %.2f s (0 MiB permanent VRAM)\n", nl, now_ns() / 1e9 - t0);
        });
    }

    // RAM-resident -> GPU-streaming vision forward pass: borrows idle wave scratch VRAM (~240 MiB max for 1024 tokens),
    // streams fp16 matrices one at a time from pageable RAM to GPU tensor cores, leaves 0 MiB permanent VRAM & 0 experts evicted.
    void encode_gpu_stream(vis::Task& t, cudaStream_t st) {
        std::lock_guard<std::mutex> lk(cpu_mu);
        ensure_cpu_loaded();
        const int px = t.w / PATCH, n = px * (t.h / PATCH), wt = t.w / CELL, ht = t.h / CELL, T = wt * ht;
        const size_t need = stream_need(n, T, t.rgb.size());
        if (!scratch_ptr || scratch_len < need) {
            fprintf(stderr, "vision (RAM->GPU): scratch %.1f MiB < need %.1f MiB, falling back to CPU\n",
                    scratch_len / 1048576.0, need / 1048576.0);
            encode_cpu_unlocked(t);
            return;
        }

        uint8_t* p = scratch_ptr;
        auto take = [&](size_t bytes) -> void* {
            void* r = p;
            p += al256(bytes);
            return r;
        };
        float* sX = (float*)take(std::max((size_t)n * D, (size_t)T * nout) * 4);
        void* sHn = take((size_t)n * D * 2);
        void* sQKV = take(std::max({ (size_t)n * 3 * D, (size_t)n * FF, (size_t)n * PK, (size_t)T * D }) * 2);
        void* sGU = take(std::max({ (size_t)n * 2 * FF * 2, (size_t)n * D * 4, t.rgb.size(), (size_t)T * nout * 2 }));
        float* szero = (float*)take((size_t)std::max(2 * FF, nout) * 4);
        float* sln = (float*)take((size_t)2 * D * 4);
        void* sw = take(std::max({ (size_t)2 * FF * D, (size_t)D * 4 * D, (size_t)nout * nout }) * 2);

        uint8_t* simg = (uint8_t*)sGU;
        void* spt = sQKV;
        void* sU = sQKV;    // disjoint in time from sQKV (attention -> FFN)
        void* sU1 = sGU;    // disjoint in time from sQKV (adapter w1 -> w2)
        uint16_t* q = (uint16_t*)sQKV;

        CK(cudaSetDevice(dev));
        CK(cudaMemsetAsync(szero, 0, (size_t)std::max(2 * FF, nout) * 4, st));
        CK(cudaMemcpyAsync(simg, t.rgb.data(), t.rgb.size(), cudaMemcpyHostToDevice, st));
        m5n_vis_patches(simg, t.h, t.w, mean, sd, spt, st);
        CK(cudaMemcpyAsync(sw, gpe.data(), gpe.size() * 2, cudaMemcpyHostToDevice, st));
        op_hgemm(spt, sw, szero, sX, n, D, PK, 0, 0, st);
        CK(cudaMemcpyAsync(sln, cpre.data(), (size_t)D * 4, cudaMemcpyHostToDevice, st));
        op_rms(sX, D, sX, D, sln, 1, n, D, eps, st);

        for (int l = 0; l < nl; l++) {
            const CpuLayer& y = cL[l];
            CK(cudaMemcpyAsync(sln, y.ln1.data(), (size_t)D * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(sln + D, y.ln2.data(), (size_t)D * 4, cudaMemcpyHostToDevice, st));
            m5n_vis_rms(sX, sln, sHn, n, eps, st);
            CK(cudaMemcpyAsync(sw, y.qkv.data(), y.qkv.size() * 2, cudaMemcpyHostToDevice, st));
            for (int i = 0; i < 3; i++)
                op_hgemm(sHn, (uint16_t*)sw + (size_t)i * D * D, szero, q + (size_t)i * n * D, n, D, D, 2, 0, st);
            m5n_vis_rope(q, n, px, theta, st);
            op_attn128(q, q + (size_t)n * D, q + (size_t)2 * n * D, (float*)sGU, 0, n, n, HEADS, HEADS, false, st);
            op_to_half((float*)sGU, (uint16_t*)sHn, (size_t)n * D, 0, st);
            CK(cudaMemcpyAsync(sw, y.o.data(), y.o.size() * 2, cudaMemcpyHostToDevice, st));
            op_hgemm(sHn, sw, szero, sX, n, D, D, 1, 0, st);
            m5n_vis_rms(sX, sln + D, sHn, n, eps, st);
            CK(cudaMemcpyAsync(sw, y.gu.data(), y.gu.size() * 2, cudaMemcpyHostToDevice, st));
            op_hgemm(sHn, sw, szero, sGU, n, 2 * FF, D, 2, 0, st);
            m5n_vis_swiglu(sGU, sU, n, 1.f / FS, st);
            CK(cudaMemcpyAsync(sw, y.down.data(), y.down.size() * 2, cudaMemcpyHostToDevice, st));
            m5n_vis_scale(sw, (size_t)D * FF, FS, st);
            op_hgemm(sU, sw, szero, sX, n, D, FF, 1, 0, st);
        }

        CK(cudaMemcpyAsync(sln, cmmn.data(), (size_t)D * 4, cudaMemcpyHostToDevice, st));
        m5n_vis_rms(sX, sln, sHn, n, eps, st);
        CK(cudaMemcpyAsync(sw, cmrg.data(), cmrg.size() * 2, cudaMemcpyHostToDevice, st));
        op_hgemm(sHn, sw, szero, sQKV, T, D, 4 * D, 2, 0, st);
        CK(cudaMemcpyAsync(sw, cw1.data(), cw1.size() * 2, cudaMemcpyHostToDevice, st));
        op_hgemm(sQKV, sw, szero, sU1, T, nout, D, 3, 0, st);
        CK(cudaMemcpyAsync(sw, cw2.data(), cw2.size() * 2, cudaMemcpyHostToDevice, st));
        op_hgemm(sU1, sw, szero, sX, T, nout, nout, 0, 0, st);

        vector<float> rows((size_t)T * nout);
        CK(cudaMemcpyAsync(rows.data(), sX, rows.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        t.nout = nout;
        t.emb.clear();
        t.emb.reserve((size_t)(wt + 1) * ht * nout);
        for (int r = 0; r < ht; r++) {
            t.emb.insert(t.emb.end(), rows.begin() + (size_t)r * wt * nout, rows.begin() + (size_t)(r + 1) * wt * nout);
            const vector<float>& e = r + 1 < ht ? brk : end;
            t.emb.insert(t.emb.end(), e.begin(), e.end());
        }
    }

    // RAM-offloaded CPU vision forward pass (0 MiB GPU VRAM; exact fp32 math matching GPU encoder)
    void encode_cpu(vis::Task& t) {
        std::lock_guard<std::mutex> lk(cpu_mu);
        ensure_cpu_loaded();
        encode_cpu_unlocked(t);
    }

    void encode_cpu_unlocked(vis::Task& t) {
        const int px = t.w / PATCH, n = px * (t.h / PATCH), wt = t.w / CELL, ht = t.h / CELL, T = wt * ht;
        const int nw = std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 12);

        auto par = [&](int count, auto&& fn) {
            if (nw <= 1 || count <= 1) {
                fn(0, count);
                return;
            }
            const int nt = std::min(nw, count);
            vector<thread> th;
            th.reserve(nt);
            for (int ti = 0; ti < nt; ti++) {
                const int a = count * ti / nt, b = count * (ti + 1) / nt;
                th.emplace_back([&, a, b] { fn(a, b); });
            }
            for (auto& x : th)
                x.join();
        };

        auto gemm_f16 = [&](const uint16_t* W, const float* A, int M, int K, float* C, int N, bool add = false) {
            const size_t ldw = (size_t)K * 2;
            if (M >= nw) {
                par(M, [&](int m0, int m1) {
                    const int mm = m1 - m0;
                    if (add) {
                        vector<float> tmp((size_t)mm * N);
                        cpug::run_f16((const uint8_t*)W, ldw, A + (size_t)m0 * K, mm, K, tmp.data(), N);
                        float* dst = C + (size_t)m0 * N;
                        for (size_t i = 0; i < (size_t)mm * N; i++)
                            dst[i] += tmp[i];
                    } else {
                        cpug::run_f16((const uint8_t*)W, ldw, A + (size_t)m0 * K, mm, K, C + (size_t)m0 * N, N);
                    }
                });
            } else {
                const int nc = (N + 63) / 64;
                par(nc, [&](int c0, int c1) {
                    const int n0 = c0 * 64, nn = std::min(N, c1 * 64) - n0;
                    if (nn <= 0)
                        return;
                    vector<float> tmp((size_t)M * nn);
                    cpug::run_f16((const uint8_t*)(W + (size_t)n0 * K), ldw, A, M, K, tmp.data(), nn);
                    for (int m = 0; m < M; m++) {
                        float* dst = C + (size_t)m * N + n0;
                        const float* src = tmp.data() + (size_t)m * nn;
                        if (add)
                            for (int j = 0; j < nn; j++)
                                dst[j] += src[j];
                        else
                            memcpy(dst, src, (size_t)nn * 4);
                    }
                });
            }
        };

        auto rms_norm = [&](const float* src, const float* w, float* dst, int rows) {
            par(rows, [&](int r0, int r1) {
                for (int r = r0; r < r1; r++) {
                    const float* x = src + (size_t)r * D;
                    float* y = dst + (size_t)r * D;
                    float ss = 0.f;
                    for (int i = 0; i < D; i++)
                        ss += x[i] * x[i];
                    const float rs = 1.f / std::sqrt(ss / D + eps);
                    for (int i = 0; i < D; i++)
                        y[i] = x[i] * rs * w[i];
                }
            });
        };

        // 1. Extract patches in 2x2 merge order (padded to PK_CPU = 640)
        vector<float> pt((size_t)n * PK_CPU, 0.f);
        par(n, [&](int p0, int p1) {
            for (int p = p0; p < p1; p++) {
                const int g = p / 4, r = p % 4;
                const int py = g / (px / 2) * 2 + r / 2, px0 = g % (px / 2) * 2 + r % 2;
                float* dst = pt.data() + (size_t)p * PK_CPU;
                for (int ch = 0; ch < 3; ch++)
                    for (int ky = 0; ky < PATCH; ky++)
                        for (int kx = 0; kx < PATCH; kx++) {
                            const size_t idx = ((size_t)(py * PATCH + ky) * t.w + px0 * PATCH + kx) * 3 + ch;
                            dst[ch * PATCH * PATCH + ky * PATCH + kx] = ((float)t.rgb[idx] / 255.f - mean[ch]) / sd[ch];
                        }
            }
        });

        vector<float> X((size_t)n * D), Hn((size_t)n * D), Q((size_t)n * D), K((size_t)n * D), V((size_t)n * D);
        vector<float> AO((size_t)n * D), GU((size_t)n * 2 * FF), U((size_t)n * FF);

        gemm_f16(cpe.data(), pt.data(), n, PK_CPU, X.data(), D);
        rms_norm(X.data(), cpre.data(), X.data(), n);

        // Precompute 2D RoPE cos/sin per patch & pair (64 pairs/head)
        vector<float> rcos((size_t)n * 64), rsin((size_t)n * 64);
        float freq[64];
        for (int j = 0; j < 64; j++) {
            const int f = j < 32 ? 2 * j : 2 * (j - 32) + 1;
            freq[j] = 1.f / std::pow(theta, f / 64.f);
        }
        for (int p = 0; p < n; p++) {
            const int g = p / 4, r = p % 4;
            const int py = g / (px / 2) * 2 + r / 2, px0 = g % (px / 2) * 2 + r % 2;
            for (int j = 0; j < 64; j++) {
                const float ang = (float)(j < 32 ? py : px0) * freq[j];
                rcos[(size_t)p * 64 + j] = std::cos(ang);
                rsin[(size_t)p * 64 + j] = std::sin(ang);
            }
        }
        auto apply_rope = [&](float* qk) {
            par(n, [&](int p0, int p1) {
                for (int p = p0; p < p1; p++) {
                    const float *cs = rcos.data() + (size_t)p * 64, *sn = rsin.data() + (size_t)p * 64;
                    for (int h = 0; h < HEADS; h++) {
                        float* v = qk + (size_t)p * D + h * HD;
                        for (int j = 0; j < 64; j++) {
                            const float a = v[2 * j], b = v[2 * j + 1];
                            v[2 * j] = a * cs[j] - b * sn[j];
                            v[2 * j + 1] = a * sn[j] + b * cs[j];
                        }
                    }
                }
            });
        };

        const float ascale = 1.f / std::sqrt((float)HD);
        for (int l = 0; l < nl; l++) {
            const CpuLayer& y = cL[l];
            rms_norm(X.data(), y.ln1.data(), Hn.data(), n);
            gemm_f16(y.qkv.data(), Hn.data(), n, D, Q.data(), D);
            gemm_f16(y.qkv.data() + (size_t)D * D, Hn.data(), n, D, K.data(), D);
            gemm_f16(y.qkv.data() + (size_t)2 * D * D, Hn.data(), n, D, V.data(), D);
            apply_rope(Q.data());
            apply_rope(K.data());

            // Full bidirectional self-attention: parallelize across HEADS * n
            par(HEADS, [&](int h0, int h1) {
                vector<float> scores(n);
                for (int h = h0; h < h1; h++) {
                    for (int qi = 0; qi < n; qi++) {
                        const float* qr = Q.data() + (size_t)qi * D + h * HD;
                        float mx = -1e30f;
                        for (int ki = 0; ki < n; ki++) {
                            const float* kr = K.data() + (size_t)ki * D + h * HD;
                            float s = 0.f;
                            for (int d = 0; d < HD; d++)
                                s += qr[d] * kr[d];
                            s *= ascale;
                            scores[ki] = s;
                            if (s > mx)
                                mx = s;
                        }
                        float sum = 0.f;
                        for (int ki = 0; ki < n; ki++) {
                            const float e = std::exp(scores[ki] - mx);
                            scores[ki] = e;
                            sum += e;
                        }
                        const float inv = 1.f / sum;
                        float* out = AO.data() + (size_t)qi * D + h * HD;
                        memset(out, 0, HD * 4);
                        for (int ki = 0; ki < n; ki++) {
                            const float w = scores[ki] * inv;
                            const float* vr = V.data() + (size_t)ki * D + h * HD;
                            for (int d = 0; d < HD; d++)
                                out[d] += w * vr[d];
                        }
                    }
                }
            });

            gemm_f16(y.o.data(), AO.data(), n, D, X.data(), D, true);
            rms_norm(X.data(), y.ln2.data(), Hn.data(), n);
            gemm_f16(y.gu.data(), Hn.data(), n, D, GU.data(), 2 * FF);
            par(n, [&](int r0, int r1) {
                for (int r = r0; r < r1; r++) {
                    const float* gr = GU.data() + (size_t)r * 2 * FF;
                    const float* ur = gr + FF;
                    float* dst = U.data() + (size_t)r * FF;
                    for (int i = 0; i < FF; i++) {
                        const float g = gr[i];
                        dst[i] = g / (1.f + std::exp(-g)) * ur[i];
                    }
                }
            });
            gemm_f16(y.down.data(), U.data(), n, FF, X.data(), D, true);
        }

        // Merge 2x2 patches + GELU adapter
        rms_norm(X.data(), cmmn.data(), Hn.data(), n);
        vector<float> M((size_t)T * D), A1((size_t)T * nout), rows((size_t)T * nout);
        gemm_f16(cmrg.data(), Hn.data(), T, 4 * D, M.data(), D);
        gemm_f16(cw1.data(), M.data(), T, D, A1.data(), nout);
        for (float& v : A1)
            v = 0.5f * v * (1.f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
        gemm_f16(cw2.data(), A1.data(), T, nout, rows.data(), nout);

        t.nout = nout;
        t.emb.clear();
        t.emb.reserve((size_t)(wt + 1) * ht * nout);
        for (int r = 0; r < ht; r++) {
            t.emb.insert(t.emb.end(), rows.begin() + (size_t)r * wt * nout, rows.begin() + (size_t)(r + 1) * wt * nout);
            const vector<float>& e = r + 1 < ht ? brk : end;
            t.emb.insert(t.emb.end(), e.begin(), e.end());
        }
    }

    // the image's block of embeddings into t.emb, on stream st (RAM -> GPU streaming or CPU when cpu_mode)
    void encode(vis::Task& t, cudaStream_t st) {
        if (cpu_mode) {
            if (st && scratch_ptr)
                encode_gpu_stream(t, st);
            else
                encode_cpu(t);
            return;
        }
        const int px = t.w / PATCH, n = px * (t.h / PATCH), wt = t.w / CELL, ht = t.h / CELL, T = wt * ht;
        uint16_t* q = (uint16_t*)QKV;
        CK(cudaMemcpyAsync(img, t.rgb.data(), t.rgb.size(), cudaMemcpyHostToDevice, st));
        m5n_vis_patches(img, t.h, t.w, mean, sd, pt, st);
        op_hgemm(pt, pe, zero, X, n, D, PK, 0, 0, st);
        op_rms(X, D, X, D, pre, 1, n, D, eps, st);
        for (Layer& y : L) {   // the residual adds in the GEMMs
            m5n_vis_rms(X, y.ln1, Hn, n, eps, st);
            for (int i = 0; i < 3; i++)
                op_hgemm(Hn, (uint16_t*)y.qkv + (size_t)i * D * D, zero, q + (size_t)i * n * D, n, D, D, 2, 0, st);
            m5n_vis_rope(q, n, px, theta, st);
            op_attn128(q, q + (size_t)n * D, q + (size_t)2 * n * D, (float*)GU, 0, n, n, HEADS, HEADS, false, st);
            op_to_half((float*)GU, (uint16_t*)Hn, (size_t)n * D, 0, st);
            op_hgemm(Hn, y.o, zero, X, n, D, D, 1, 0, st);
            m5n_vis_rms(X, y.ln2, Hn, n, eps, st);
            op_hgemm(Hn, y.gu, zero, GU, n, 2 * FF, D, 2, 0, st);
            m5n_vis_swiglu(GU, U, n, 1.f / FS, st);
            op_hgemm(U, y.down, zero, X, n, D, FF, 1, 0, st);
        }

        m5n_vis_rms(X, mmn, Hn, n, eps, st);
        op_hgemm(Hn, mrg, zero, QKV, T, D, 4 * D, 2, 0, st);   // 4 patches in merge order make one row of 4 D
        op_hgemm(QKV, w1, zero, U, T, nout, D, 3, 0, st);      // GELU (tanh form)
        op_hgemm(U, w2, zero, X, T, nout, nout, 0, 0, st);
        vector<float> rows((size_t)T * nout);
        CK(cudaMemcpyAsync(rows.data(), X, rows.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        // the block: (wt rows, [IMG_BREAK]) x ht, the last break [IMG_END]
        t.nout = nout;
        t.emb.clear();
        t.emb.reserve((size_t)(wt + 1) * ht * nout);
        for (int r = 0; r < ht; r++) {
            t.emb.insert(t.emb.end(), rows.begin() + (size_t)r * wt * nout, rows.begin() + (size_t)(r + 1) * wt * nout);
            const vector<float>& e = r + 1 < ht ? brk : end;
            t.emb.insert(t.emb.end(), e.begin(), e.end());
        }
    }
};

}   // namespace m5n
#endif
