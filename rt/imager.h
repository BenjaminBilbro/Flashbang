#pragma once
// The image generator (RUNTIME.md 2.8): an image model on one GPU, its queue of requests, and their steps between the language
// model's on that GPU's lane.
#include "../src/std.h"
#include "../model/models.h"
#include "flux.h"
#include "image.h"
#include "lanes.h"
#include "net.h"
#include <fstream>

namespace img {

// the image model in a package, its manifests read (null: none, or not a supported one)
inline unique_ptr<Model> open(const string& path, bool direct, const ImageInfo*& info) {
    fbr::Model m;
    info = nullptr;
    if (!m.load(path, false, direct))
        return nullptr;

    if (const fbr::Tensor* t = m.find("emb_in.image.weight")) {
        int layers = 0;
        while (m.find("single_blocks." + to_string(layers) + ".q_proj.weight"))
            layers++;
        info = find_image_model(ImageArch::FLUX3, (int)t->ne[1], layers);
    }

    unique_ptr<Model> r;
    if (info && info->arch == ImageArch::FLUX3)
        r = make_unique<flux::Model>();
    return r && r->load(path, direct) ? std::move(r) : nullptr;
}

// --mode image: the image of <file> (width, height, steps, previews, seed, then the prompt's tokens, as text) into <file>.ppm,
// from the latents in <file>.noise if there are some
inline int test(Model& m, const ImageInfo* info, const string& file) {
    Task t;
    std::ifstream f(file);
    f >> t.w >> t.h >> t.steps >> t.previews >> t.seed;
    for (int k; f >> k;)
        t.prompt.push_back(k);
    if (std::ifstream n(file + ".noise", std::ios::binary); n) {
        t.noise.resize((size_t)t.w * t.h / 2);
        n.read((char*)t.noise.data(), t.noise.size() * 4);
    }

    if (!m.valid(t)) {
        fprintf(stderr, "%s: the sides must be multiples of 16 within %d pixels, the prompt 1 to %d tokens\n", file.c_str(), m.max_px, m.max_text);
        return 1;
    }

    Spaces sp;
    const size_t vram = m.bytes(), ram = m.host_bytes();
    printf("%s: %zu MiB of VRAM on GPU%d, %zu MiB of pinned RAM\n", info->name, vram >> 20, m.dev, ram >> 20);
    uint64_t t0 = now_ns();
    m.place(sp.add("image", m.dev, vram), sp.add("image host", -1, ram));
    cu_init();
    CK(cudaGetLastError());
    printf("loaded in %.1f s\n", (now_ns() - t0) / 1e9);

    const cudaStream_t st = cudaStreamPerThread;   // fbcu's
    for (int run = 0; run < 2; run++) {
        uint64_t ms[3] = {};
        size_t pieces = 0, longest = 0;
        t0 = now_ns();
        for (t.phase = 0; t.phase < m.phases(t); t.phase++) {
            const uint64_t a = now_ns();
            for (Piece& p : m.plan(t)) {
                p.run(st);
                pieces++;
                if (run) {   // each by itself
                    const uint64_t b = now_ns();
                    CK(cudaStreamSynchronize(st));
                    longest = std::max(longest, (size_t)(now_ns() - b));
                    ms[p.kind - K_ITEXT >= 0 && p.kind <= K_DECODE ? p.kind - K_ITEXT : 0] += now_ns() - b;
                }
            }
            CK(cudaStreamSynchronize(st));
            if (!run)
                ms[t.phase ? 1 : 0] += now_ns() - a;
            if (const uint8_t* rgb = m.picture(t)) {
                std::ofstream o(file + (t.phase + 1 < m.phases(t) ? "." + to_string(t.phase) : "") + ".ppm", std::ios::binary);
                o << "P6\n" << t.w << " " << t.h << "\n255\n";
                o.write((const char*)rgb, (size_t)t.w * t.h * 3);
            }
        }

        printf("%d x %d, %zu prompt tokens, %d steps: %.0f ms, %zu pieces", t.w, t.h, t.prompt.size(), t.steps, (now_ns() - t0) / 1e6, pieces);
        if (run)
            printf(" one at a time (prompt %.0f, steps %.0f, decoder %.0f; the longest piece %.2f ms)\n", ms[0] / 1e6, ms[1] / 1e6, ms[2] / 1e6,
                   longest / 1e6);
        else
            printf(" (prompt %.0f, the rest %.0f)\n", ms[0] / 1e6, ms[1] / 1e6);
    }

    return 0;
}

// the front end's request (F_IMAGE): id, width, height, steps, previews, the seed's halves, the prompt's tokens
inline shared_ptr<Task> request(const string& p, uint64_t client) {
    const uint32_t* u = (const uint32_t*)p.data();
    if (p.size() < 28)
        return nullptr;

    auto t = make_shared<Task>();
    t->id = u[0];
    t->client = client;
    t->w = (int)u[1];
    t->h = (int)u[2];
    t->steps = (int)u[3];
    t->previews = (int)u[4];
    t->seed = u[5] | (uint64_t)u[6] << 32;
    t->prompt.assign(u + 7, u + p.size() / 4);
    return t;
}

// the requests, one image made at a time: each of its phases is a step on the model's GPU lane. All but the jobs run on the
// conductor
struct Imager {
    enum State : uint32_t { STEP, PREVIEW, DONE, CANCELLED, REFUSED };   // of an answer

    // an answer (F_PICTURE) and its picture, sent in parts as the front end's ring has room
    struct Answer {
        uint32_t head[8];   // id, state, steps done, steps, width, height, the picture's bytes, the part's offset
        uint64_t client;
        vector<uint8_t> rgb;
    };

    static constexpr size_t PART = 1 << 20;

    Model& m;
    GpuLane* lane;
    Lane* host;   // plans the first phase: its noise and tables take tens of ms
    Net& net;
    int row;      // its telemetry row: a span per phase

    deque<shared_ptr<Task>> q;   // the first is being made
    Step* step = nullptr;        // its step in flight
    vector<Piece> pieces;        // of its first phase, once planned
    bool planned = false;
    deque<Answer> out;

    bool gone(const Task& t) const { return t.cancelled || (t.client && t.client != net.client); }

    void answer(const Task& t, State s, const uint8_t* rgb = nullptr) {
        const uint32_t n = rgb ? (uint32_t)t.w * t.h * 3 : 0;
        out.push_back({ { t.id, s, (uint32_t)t.phase, (uint32_t)t.steps, (uint32_t)t.w, (uint32_t)t.h, n, 0 }, t.client, { rgb, rgb + n } });
    }

    void add(shared_ptr<Task> t) {
        if (m.valid(*t))
            q.push_back(std::move(t));
        else
            answer(*t, REFUSED);
    }

    void cancel(uint64_t client, uint32_t id) {
        for (auto& t : q)
            t->cancelled |= t->client == client && t->id == id;
    }

    // the next step, if none is in flight
    void start(uint32_t& next_id) {
        while (!step && !planned && !q.empty() && gone(*q.front())) {
            answer(*q.front(), CANCELLED);
            q.pop_front();
        }

        if (step || q.empty())
            return;

        Task& t = *q.front();
        step = new Step;
        step->id = next_id++;
        step->wave = -1;
        step->t0 = now_ns();
        span(t, step->t0, 2);
        if (!t.phase && !planned) {
            t.t0 = step->t0;
            add_job(step, host, K_ITEXT, -1)->cpu = [this, &t](Job&, int) { pieces = m.plan(t); };
            submit(step);
            return;
        }

        if (t.phase)
            pieces = m.plan(t);
        vector<Job*> jobs;
        Job *last = nullptr, *copy = nullptr;   // the last compute piece; a copy the next one waits for
        for (Piece& p : pieces) {
            Job* j = add_job(step, lane, p.kind, p.layer, p.stream);
            j->gpu = [run = std::move(p.run)](Job&, void* st) { run((cudaStream_t)st); };
            j->aux = p.bytes;
            jobs.push_back(j);
            if (p.stream) {
                j->what = C_WEIGHTS;
                if (p.after >= 0)
                    edge(jobs[p.after], j);
                copy = j;
                continue;
            }

            if (last)
                edge(last, j);
            if (copy) {   // once it is done: launched before, the language model's kernels would wait behind it
                j->wait++;
                copy->on_done.push_back(j);
            }
            last = j;
            copy = nullptr;
        }

        pieces.clear();
        submit(step);
    }

    // the step's span, to te (flags: 1 over, 2 opening)
    void span(const Task& t, uint64_t te, uint16_t flags) {
        g_tel.emit({ step->t0, te, step->id, (uint32_t)t.phase, (uint16_t)row, (uint8_t)(t.phase ? K_DENOISE : K_ITEXT), 0, -1, flags });
    }

    // its step is over, at te
    void done(uint64_t te) {
        Task& t = *q.front();
        span(t, te, 1);
        step = nullptr;
        planned = !t.phase && !planned;
        if (planned)
            return;

        const uint8_t* rgb = m.picture(t);
        const bool last = t.phase + 1 == m.phases(t);
        answer(t, last ? DONE : rgb ? PREVIEW : STEP, rgb);
        if (last) {
            printf("image %u: %d x %d, %zu prompt tokens, %d steps in %.2f s\n", t.id, t.w, t.h, t.prompt.size(), t.steps, (te - t.t0) / 1e9);
            q.pop_front();
        } else {
            t.phase++;
        }
    }

    void flush() {
        for (; !out.empty(); out.pop_front()) {
            Answer& a = out.front();
            do {
                if (a.client != net.client)
                    break;
                if (net.room() < 4 * PART)
                    return;

                const size_t n = std::min(PART, a.rgb.size() - a.head[7]);
                string b((const char*)a.head, sizeof a.head);
                b.append((const char*)a.rgb.data() + a.head[7], n);
                net.send(F_PICTURE, b.data(), b.size(), a.client);
                a.head[7] += (uint32_t)n;
            } while (a.head[7] < a.rgb.size());
        }
    }
};

}   // namespace img
