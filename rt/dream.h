#pragma once
// Residual view, pictures of a language model's state (rt/mind.h). FLUX 3's here: the DFlash2 taps projected onto its prompt
// rows (flux::Model::ctx), in place of a prompt's, by a small transformer fitted on replies the text encoder read too
// (dream_map); MOSS-Image's in rt/moss.h.
// While a reply runs, frames follow one another (dream_mode): new pictures (snapshots), or the last picture with most of its
// noise back (blended, new noise each time); blended ones that settle on one layout start again from noise alone (settle).
// --mode dream, for fitting and trying projections: ctx written out, and pictures from such rows. The file is a list of:
//   enc <token ids>                                            the prompt's ctx rows [text_rows][D], appended to <file>.ctx
//   map <taps file> <first row> <rows> <gain> <no_text>         the projection's (dream_map) of rows of taps, appended likewise
//   pic <out.ppm> <w> <h> <steps> <from> <seed> <ctx file> <first row> <rows>
//       a picture from those rows (a multiple of 80); from > 0: the last picture, its noise back to that of step `from`
#include "flux.h"
#include "mind.h"
#include <fstream>
#include <random>
#include <sstream>

namespace img {

// what an image model that paints a language model's state has: its frames, and when blended ones settle
struct Dreaming {
    struct Look {   // the dream_ settings
        bool on = false;      // dream
        bool blend = false;   // dream_mode
        int size = 256;
        int steps = 4;
        float noise = 0.98f;
        bool same = false;    // the noise of a reply's pictures
        float gain = 1.5f;    // the network's answers are too small (regression to the mean)
        int tokens = 72;
        float no_text = 2.5f;   // steps away from lettering
    };

    struct Frame : Task {
        float gain = 1;
        int tokens = 0;
        float no_text = 0;
    };

    // Blended pictures can settle on one layout the model's state no longer moves: the noise replaces their detail, not
    // their layout (it is white, a picture's power is in its low frequencies), and with little noise they turn into a
    // pattern that paints itself again. A layout: brightness in 32 x 32 cells, less its mean, over its deviation. After
    // STUCK pictures in a row whose layout correlates above STILL with the one KEPT before, the next starts from noise
    // alone. Over 512 x 512 pictures of the 35B's replies, 8 back, 5th to 95th percentile: -0.28 to 0.45 with dream_noise
    // 94; 0.62 to 0.84 at 80, a layout that stayed or stripes taking over; above 0.9 once they had
    static constexpr int KEPT = 8, STUCK = 8;
    static constexpr float STILL = 0.6f;
    vector<vector<float>> layouts;   // the last KEPT pictures', the newest last
    int still = 0;                   // pictures in a row whose layout stayed
    int frames = 0;

    virtual ~Dreaming() = default;

    // the next frame of sequence id's pictures, for client
    virtual shared_ptr<Task> frame(uint32_t id, uint64_t client, const Look& k) = 0;

    // what a frame has whatever the model: of side pixels at most
    shared_ptr<Frame> frame_of(uint32_t id, uint64_t client, const Look& k, int side) {
        auto t = make_shared<Frame>();
        t->id = id;
        t->client = client;
        t->w = t->h = std::min(k.size, side / 16 * 16);
        t->steps = std::clamp(k.steps, 1, 50);
        t->gain = std::clamp(k.gain, 0.f, 5.f);
        t->tokens = std::max(k.tokens, 1);
        t->no_text = std::clamp(k.no_text, 0.f, 5.f);
        t->dream = k.blend ? 2 : 1;
        if (t->dream == 2 && still >= STUCK) {   // settled (settle)
            printf("dream: the layout settled, a picture from noise\n");
            t->dream = 1, still = 0;
        }
        // blended: new noise each time (the same, painted on again and again, becomes part of the picture within a few)
        t->seed = k.same && !k.blend ? id : ((uint64_t)id << 32) + frames;
        return t;
    }

    void settle(const uint8_t* p, int w, int h, bool blended) {
        const int N = 32 * 32;
        vector<float> c(N), n(N);
        for (int y = 0; y < h; y += 4)   // every 16th pixel
            for (int x = 0; x < w; x += 4) {
                const int i = y * 32 / h * 32 + x * 32 / w;
                const uint8_t* q = p + ((size_t)y * w + x) * 3;
                c[i] += 0.3f * q[0] + 0.59f * q[1] + 0.11f * q[2];
                n[i]++;
            }
        float m = 0, v = 0;
        for (int i = 0; i < N; i++)
            m += c[i] /= std::max(n[i], 1.f);
        for (float& x : c)
            x -= m / N, v += x * x;
        for (float& x : c)
            x /= sqrtf(v / N) + 1e-3f;

        if (!blended)
            layouts.clear();
        float r = 0;
        for (int i = 0; layouts.size() == KEPT && i < N; i++)
            r += c[i] * layouts[0][i];
        still = layouts.size() == KEPT && r / N > STILL ? still + 1 : 0;
        layouts.push_back(std::move(c));
        if (layouts.size() > KEPT)
            layouts.erase(layouts.begin());
    }
};

struct Dreamer : flux::Model, Dreaming {
    static constexpr int T = TPAD;   // rows of a frame's prompt

    // the projection's file: "DRM2", then int32 K, D, N, npre, npost, special, H, L, then f32 mean[N + npost][D], pre[npre][D],
    // letters[D], pos[N + npost][H], none[H], norms[2 L + 1][H], then bf16 in[H][K], L times (q, k, v, o [H][H], gate, up
    // [2 H][H], down[H][2 H]), out[D][H]. From the taps x of the text's N places (none before its first; the npost after it
    // take the last one's): h = in x + pos; L times h += o attention(rms(h)), causal, in heads of 128, and h += down
    // SwiGLU(rms(h)); then a text's row is mean + gain out rms(h) - no_text letters, one after it mean + out rms(h)
    int K = 0, N = 0, npre = 0, npost = 0, H = 0, L = 0;
    vector<float> mean, pre;
    vector<float> letters;   // from prompts of scenes to those of pages, slides and signs about them
    vector<float> pos, none, norms;
    vector<uint16_t> W;
    float* gnorms = nullptr;   // on the GPU
    uint16_t* w = nullptr;
    int mine = 0;         // lat holds a frame of this many pixels a side

    bool map(const string& path) {
        std::ifstream f(path, std::ios::binary);
        char magic[4] = {};
        int32_t h[8] = {};
        f.read(magic, 4);
        f.read((char*)h, sizeof h);
        if (!f || memcmp(magic, "DRM2", 4) || h[1] != D || h[2] + h[3] + h[4] != T || h[6] % 128)
            return false;

        K = h[0], N = h[2], npre = h[3], npost = h[4], H = h[6], L = h[7];
        auto get = [&](auto& v, size_t n) {
            v.resize(n);
            f.read((char*)v.data(), n * sizeof v[0]);
        };
        get(mean, (size_t)(N + npost) * D);
        get(pre, (size_t)npre * D);
        get(letters, D);
        get(pos, (size_t)(N + npost) * H);
        get(none, H);
        get(norms, (size_t)(2 * L + 1) * H);
        get(W, (size_t)H * K + (size_t)L * 10 * H * H + (size_t)D * H);
        g_mind.K = K;
        g_mind.special = h[5];
        return !!f;
    }

    size_t bytes() override { return flux::Model::bytes() + W.size() * 2 + norms.size() * 4 + 512; }

    void place(Space* gpu, Space* host) override {
        flux::Model::place(gpu, host);
        w = (uint16_t*)gpu->alloc(W.size() * 2, "image weights");
        gnorms = (float*)gpu->alloc(norms.size() * 4, "image weights");
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(w, W.data(), W.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(gnorms, norms.data(), norms.size() * 4, cudaMemcpyHostToDevice));
        vector<uint16_t>().swap(W);
    }

    vector<Piece> plan(Task& t) override {
        if (!t.dream) {
            mine = 0;
            return flux::Model::plan(t);
        }

        Frame& f = static_cast<Frame&>(t);
        vector<Piece> r;
        pic = false;
        lora_copy(r);
        if (t.phase) {
            if (t.dream == 2 && t.phase > 1 && t.phase < t.steps - 1)
                state(f, r);   // the model's state by now
            step(t, t.phase - 1, r);
            if (t.phase == t.steps) {
                decode(t, sigma(t, t.phase), r);
                pic = true;
                lora_up = false;
            }
            return r;
        }

        if (mine != t.w)   // no picture to go on from
            t.dream = 1, t.from = 1;
        const size_t nl = (size_t)image_rows(t) * CH;
        const float a = sigma(t, 0);
        if (t.dream == 2)
            r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) { op_copy(vel, lat, nl, st); } });
        start(t, r);   // the noise into lat
        if (t.dream == 2)
            r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
                op_axpy(lat, lat, a - 1, nl, st);
                op_axpy(lat, vel, 1 - a, nl, st);
            } });
        state(f, r);
        mine = t.w;
        last.clear();   // ctx holds no prompt's rows
        frames++;
        return r;
    }

    const uint8_t* picture(const Task& t) override {
        const uint8_t* p = flux::Model::picture(t);
        if (p && t.dream)
            settle(p, t.w, t.h, t.dream == 2);
        return p;
    }

    // ctx from the followed sequence's last rows
    void state(Frame& f, vector<Piece>& r) {
        const int n = g_mind.take(h_emb, std::min(f.tokens, N), f.upto);
        project(n, f.gain, f.no_text, r);
    }

    // ctx from the n rows of taps at h_emb, the text's last; before its first one the mean row of each place
    void project(int n, float gain, float no_text, vector<Piece>& r) {
        const int M = N + npost, first = N - n;
        float *base = h_emb + (size_t)N * K, *x0 = base + (size_t)T * D;
        memcpy(base, pre.data(), pre.size() * 4);
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < D; j++)
                base[(size_t)(npre + i) * D + j] = mean[(size_t)i * D + j] - (i < N ? no_text * letters[j] : 0);
            for (int j = 0; j < H; j++)
                x0[(size_t)i * H + j] = pos[(size_t)i * H + j] + (i < first ? none[j] : 0);
        }

        const size_t HH = (size_t)H * H;
        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
            CK(cudaMemcpyAsync(ctx, base, (size_t)T * D * 4, cudaMemcpyHostToDevice, st));
            if (!n)
                return;

            CK(cudaMemcpyAsync(TX, x0, (size_t)M * H * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(feat, h_emb, (size_t)n * K * 4, cudaMemcpyHostToDevice, st));
            op_gemmf(w, 2, feat, TU, n, H, K, 1, st);
            op_add(TX + (size_t)first * H, TU, (size_t)n * H, st);
            for (int i = N; i < M; i++)
                op_add(TX + (size_t)i * H, TU + (size_t)(n - 1) * H, H, st);
        } });
        if (!n)
            return;

        for (int l = 0; l < L; l++)
            r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
                const uint16_t* b = w + (size_t)H * K + l * 10 * HH;
                const float* s = gnorms + (size_t)2 * l * H;
                void* qkv[3] = { TQ, TK, TV };
                op_rms(TX, H, TN, H, s, 1, M, H, 1e-6f, st);
                for (int i = 0; i < 3; i++) {
                    op_gemmf(b + i * HH, 2, TN, TU, M, H, H, 1, st);
                    op_head_norm(TU, nullptr, nullptr, true, qkv[i], M, H / 128, st);   // to f16
                }
                op_attn128(TQ, TK, TV, TC, 0, M, M, H / 128, H / 128, true, st);
                op_gemmf(b + 3 * HH, 2, TC, TN, M, H, H, 1, st);
                op_add(TX, TN, (size_t)M * H, st);

                op_rms(TX, H, TN, H, s + H, 1, M, H, 1e-6f, st);
                op_gemmf(b + 4 * HH, 2, TN, TU, M, 4 * H, H, 1, st);
                op_swiglu_halves(TU, TC, M, 2 * H, st);
                op_gemmf(b + 8 * HH, 2, TC, TN, M, H, 2 * H, 1, st);
                op_add(TX, TN, (size_t)M * H, st);
            } });

        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
            op_rms(TX, H, TN, H, gnorms + (size_t)2 * L * H, 1, M, H, 1e-6f, st);
            op_gemmf(w + (size_t)H * K + L * 10 * HH, 2, TN, TU, M, D, H, 1, st);
            op_axpy(ctx + (size_t)(npre + first) * D, TU + (size_t)first * D, gain, (size_t)n * D, st);
            op_add(ctx + (size_t)(npre + N) * D, TU + (size_t)N * D, (size_t)npost * D, st);
        } });
    }

    shared_ptr<Task> frame(uint32_t id, uint64_t client, const Look& k) override {
        auto t = frame_of(id, client, k, (int)std::sqrt(max_px));
        t->prompt.assign(T, 0);
        if (const float a = std::clamp(k.noise, 0.01f, 1.f); t->dream == 2)
            t->from = a / (6.93f - 5.93f * a);   // sigma's inverse
        return t;
    }
};

inline int dream(flux::Model& m, const string& file) {
    Spaces sp;
    const size_t vram = m.bytes(), ram = m.host_bytes();
    m.place(sp.add("image", m.dev, vram), sp.add("image host", -1, ram));
    cu_init();
    CK(cudaGetLastError());

    constexpr int D = flux::Model::D, CH = flux::Model::CH;
    const cudaStream_t st = cudaStreamPerThread;   // fbcu's
    auto run = [&](Task& t) {
        for (Piece& p : m.plan(t))
            p.run(st);
        CK(cudaStreamSynchronize(st));
    };

    std::ifstream in(file);
    std::ofstream out;
    vector<float> rows, x;
    int n = 0;
    const uint64_t t0 = now_ns();
    for (string line; std::getline(in, line);) {
        std::istringstream s(line);
        string what, name, from_file;
        Task t;
        s >> what;
        if (what == "enc") {
            for (int k; s >> k;)
                t.prompt.push_back(k);
            if (!m.valid(t))
                return 1;

            run(t);
            rows.resize((size_t)m.text_rows(t) * D);
            CK(cudaMemcpy(rows.data(), m.ctx, rows.size() * 4, cudaMemcpyDeviceToHost));
            if (!out.is_open())
                out.open(file + ".ctx", std::ios::binary);
            out.write((const char*)rows.data(), rows.size() * 4);
        } else if (Dreamer* d = dynamic_cast<Dreamer*>(&m); d && what == "map") {
            size_t at = 0;
            int k = 0;
            float gain = 1, no_text = 0;
            s >> from_file >> at >> k >> gain >> no_text;
            std::ifstream f(from_file, std::ios::binary);
            f.seekg((std::streamoff)(at * d->K * 4));
            if (k > d->N || !f.read((char*)m.h_emb, (size_t)k * d->K * 4))
                return 1;

            vector<Piece> r;
            d->project(k, gain, no_text, r);
            for (Piece& p : r)
                p.run(st);
            rows.resize((size_t)Dreamer::T * D);
            CK(cudaMemcpyAsync(rows.data(), m.ctx, rows.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (!out.is_open())
                out.open(file + ".ctx", std::ios::binary);
            out.write((const char*)rows.data(), rows.size() * 4);
        } else if (what == "pic") {
            int from = 0, T = 0;
            size_t at = 0;
            s >> name >> t.w >> t.h >> t.steps >> from >> t.seed >> from_file >> at >> T;
            t.prompt.assign(T, 0);
            rows.resize((size_t)T * D);
            std::ifstream f(from_file, std::ios::binary);
            f.seekg((std::streamoff)(at * D * 4));
            if (!m.valid(t) || T % flux::Model::TPAD || !f.read((char*)rows.data(), rows.size() * 4))
                return 1;

            const size_t nl = (size_t)m.image_rows(t) * CH;
            if (from) {
                x.resize(nl);
                CK(cudaMemcpy(x.data(), m.lat, nl * 4, cudaMemcpyDeviceToHost));
                std::mt19937_64 g(t.seed);
                std::normal_distribution<float> noise;
                const float a = m.sigma(t, from);
                for (float& v : x)
                    v = (1 - a) * v + a * noise(g);
                t.noise = x;
            }

            m.last = t.prompt;   // no prompt to encode: ctx is the file's
            run(t);
            CK(cudaMemcpy(m.ctx, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice));
            for (t.phase = from + 1; t.phase <= t.steps; t.phase++)
                run(t);
            std::ofstream o(name, std::ios::binary);
            o << "P6\n" << t.w << " " << t.h << "\n255\n";
            o.write((const char*)m.picture(t), (size_t)t.w * t.h * 3);
        } else {
            continue;
        }

        if (++n % 500 == 0)
            printf("%d in %.0f s\n", n, (now_ns() - t0) / 1e9), fflush(stdout);
    }

    printf("%d in %.1f s\n", n, (now_ns() - t0) / 1e9);
    return 0;
}

}   // namespace img
