#pragma once
// Pictures of what a language model has in mind: its DFlash2 taps (rt/mind.h) projected onto FLUX's prompt rows
// (flux::Model::ctx), in place of a prompt's. A linear map, fitted on replies the text encoder read too (dream_map).
// While a reply runs, frames follow one another (dream): new pictures (snapshots), or the last picture with most of its
// noise back (continuous).
// --mode dream, for fitting and trying maps: ctx written out, and pictures from such rows. The file is a list of:
//   enc <token ids>                                            the prompt's ctx rows [text_rows][D], appended to <file>.ctx
//   pic <out.ppm> <w> <h> <steps> <from> <seed> <ctx file> <first row> <rows>
//       a picture from those rows (a multiple of 80); from > 0: the last picture, its noise back to that of step `from`
#include "flux.h"
#include "mind.h"
#include <fstream>
#include <random>
#include <sstream>

namespace img {

struct Dreamer : flux::Model {
    static constexpr int T = TPAD;   // rows of a frame's prompt

    struct Look {   // the dream_ settings
        int mode = 0;         // dream
        int size = 512;
        int steps = 8;
        float noise = 0.98f;
        bool same = false;    // the noise of a reply's pictures
        float gain = 1.5f;    // the fit's answers are too small (regression to the mean)
        int tokens = 72;
        float no_text = 2;    // steps away from lettering
    };

    struct Frame : Task {
        float gain = 1;
        int tokens = 0;
        float no_text = 0;
    };

    // the map's file: "DRM1", then int32 K, D, N, npre, npost, special, then f32 off[D], bias[N][D], pre[npre][D],
    // post[npost][D], then bf16 G[D][K], then f32 letters[D] (none in an old file). A row of taps x at place i of N is
    // bias[i] + gain (G x - off) - no_text letters
    int K = 0, N = 0, npre = 0, npost = 0;
    vector<float> off, bias, pre, post;
    vector<float> letters;   // from prompts of scenes to those of pages, slides and signs about them
    vector<uint16_t> G;
    void* g = nullptr;    // G on the GPU
    int mine = 0;         // lat holds a frame of this many pixels a side
    int frames = 0;

    bool map(const string& path) {
        std::ifstream f(path, std::ios::binary);
        char magic[4] = {};
        int32_t h[6] = {};
        f.read(magic, 4);
        f.read((char*)h, sizeof h);
        if (!f || memcmp(magic, "DRM1", 4) || h[1] != D || h[2] + h[3] + h[4] < T)
            return false;

        K = h[0], N = h[2], npre = h[3], npost = h[4];
        auto get = [&](auto& v, size_t n) {
            v.resize(n);
            f.read((char*)v.data(), n * sizeof v[0]);
        };
        get(off, D);
        get(bias, (size_t)N * D);
        get(pre, (size_t)npre * D);
        get(post, (size_t)npost * D);
        get(G, (size_t)D * K);
        g_mind.K = K;
        g_mind.special = h[5];
        if (!f)
            return false;

        get(letters, D);
        if (!f)
            letters.assign(D, 0);
        return true;
    }

    size_t bytes() override { return flux::Model::bytes() + G.size() * 2 + 256; }

    void place(Space* gpu, Space* host) override {
        flux::Model::place(gpu, host);
        g = gpu->alloc(G.size() * 2, "image weights");
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(g, G.data(), G.size() * 2, cudaMemcpyHostToDevice));
        vector<uint16_t>().swap(G);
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
                state(f, r);   // what it has in mind by now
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

    // ctx from the followed sequence's last rows; before its first ones the mean row of each place
    void state(Frame& f, vector<Piece>& r) {
        const int most = T - npre - npost, n = g_mind.take(h_emb, std::min(f.tokens, most), f.upto), r0 = T - npost - n;
        const float gain = f.gain;
        float* base = h_emb + (size_t)most * K;
        memcpy(base, pre.data(), pre.size() * 4);
        for (int i = npre; i < T - npost; i++)
            for (int j = 0; j < D; j++)
                base[(size_t)i * D + j] = bias[(size_t)(i + N + npost - T) * D + j] - (i < r0 ? 0 : gain * off[j]) - f.no_text * letters[j];
        memcpy(base + (size_t)(T - npost) * D, post.data(), post.size() * 4);

        r.push_back({ K_ITEXT, -1, [=, this](cudaStream_t st) {
            CK(cudaMemcpyAsync(ctx, base, (size_t)T * D * 4, cudaMemcpyHostToDevice, st));
            if (!n)
                return;

            CK(cudaMemcpyAsync(feat, h_emb, (size_t)n * K * 4, cudaMemcpyHostToDevice, st));
            op_gemmf(g, 2, feat, TU, n, D, K, 1, st);
            op_axpy(ctx + (size_t)r0 * D, TU, gain, (size_t)n * D, st);
        } });
    }

    // the next frame of sequence id's pictures, for client
    shared_ptr<Task> frame(uint32_t id, uint64_t client, const Look& k) {
        auto t = make_shared<Frame>();
        t->id = id;
        t->client = client;
        t->prompt.assign(T, 0);
        t->w = t->h = std::min(k.size, (int)std::sqrt(max_px) / 16 * 16);
        t->steps = std::clamp(k.steps, 1, 50);
        t->gain = std::clamp(k.gain, 0.f, 5.f);
        t->tokens = std::max(k.tokens, 1);
        t->no_text = std::clamp(k.no_text, 0.f, 5.f);
        t->seed = k.same ? id : ((uint64_t)id << 32) + frames;
        t->dream = k.mode == 1 ? 2 : 1;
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
