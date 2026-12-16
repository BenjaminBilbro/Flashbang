#pragma once
// The image generator (RUNTIME.md 2.8): an image model on one GPU, its queue of requests, and their steps between the language
// model's on that GPU's lane.
#include "../src/std.h"
#include "../model/models.h"
#include "flux.h"
#include "image.h"
#include "lanes.h"
#include "moss.h"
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
    } else if (const fbr::Tensor* t = m.find("video_embedder.weight")) {
        int layers = 0;
        while (m.find("layers." + to_string(layers) + ".proj.q.weight"))
            layers++;
        info = find_image_model(ImageArch::MOSS, (int)t->ne[1], layers);
    }

    unique_ptr<Model> r;
    if (info && info->arch == ImageArch::FLUX3)
        r = make_unique<flux::Model>();
    else if (info && info->arch == ImageArch::MOSS)
        r = make_unique<moss::Model>();
    return r && r->load(path, direct) ? std::move(r) : nullptr;
}

// --mode image: the image of <file> (width, height, steps, previews, seed, then the prompt's tokens, as text) into <file>.ppm,
// from the latents in <file>.noise if there are some, with the LoRAs listed
inline int test(Model& m, const ImageInfo* info, const string& file, const string& loras) {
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
        fprintf(stderr, "%s: the sides must be multiples of 16 from 64 to %d, within %d pixels, the prompt 1 to %d tokens\n", file.c_str(), m.SIDE,
                m.max_px, m.max_text);
        return 1;
    }

    Spaces sp;
    const size_t vram = m.bytes(), ram = m.host_bytes();
    printf("%s: %zu MiB of VRAM on GPU%d, %zu MiB of pinned RAM\n", info->name, vram >> 20, gpu_no(m.dev), ram >> 20);
    uint64_t t0 = now_ns();
    m.place(sp.add("image", m.dev, vram), sp.add("image host", -1, ram));
    cu_init();
    CK(cudaGetLastError());
    printf("loaded in %.1f s\n", (now_ns() - t0) / 1e9);
    m.lora_host = sp.add("image LoRAs", -1, 0);
    t0 = now_ns();
    if (string why; !m.loras(loras, why)) {
        fprintf(stderr, "%s\n", why.c_str());
        return 1;
    }
    if (!loras.empty())
        printf("LoRAs: %zu MiB read in %.2f s, room for %zu MiB\n", m.lora_bytes(loras) >> 20, (now_ns() - t0) / 1e9, m.lora_room() >> 20);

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
    enum State : uint32_t { STEP, PREVIEW, DONE, CANCELLED, REFUSED, DREAM };   // of an answer (DREAM: a frame, its id the sequence's)

    // an answer (F_PICTURE) and its picture, sent in parts as the front end's ring has room
    struct Answer {
        uint32_t head[8];   // id, state, steps done (DREAM: the tokens the sequence had run), steps, width, height, the picture's bytes, the part's offset
        uint64_t client;
        vector<uint8_t> rgb;
    };

    static constexpr size_t PART = 1 << 20;

    Model& m;
    GpuLane* lane;
    Lane* host;   // plans the first phase: its noise and tables take tens of ms
    Net& net;

    deque<shared_ptr<Task>> q;   // the first is being made
    Step* step = nullptr;        // its step in flight
    vector<Piece> pieces;        // of its first phase, once planned
    bool planned = false;
    deque<Answer> out;

    string want;            // the list of LoRAs to load before the next image
    bool fresh = false;     // it is new
    bool loading = false;   // step reads it
    string lora_note;       // how that went (F_LORAS)

    void loras(string list) {
        if (list == want && !lora_note.empty() && !fresh && !loading)
            net.send(F_LORAS, lora_note.data(), lora_note.size());
        fresh |= list != want;
        want = std::move(list);
    }

    bool gone(const Task& t) const { return t.cancelled || (t.client && t.client != net.client); }

    void answer(const Task& t, State s, const uint8_t* rgb = nullptr) {
        const uint32_t n = rgb ? (uint32_t)t.w * t.h * 3 : 0;
        out.push_back({ { t.id, s, (uint32_t)(t.dream ? t.upto : t.phase), (uint32_t)t.steps, (uint32_t)t.w, (uint32_t)t.h, n, 0 }, t.client, { rgb, rgb + n } });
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

        if (fresh && !step && !planned && (q.empty() || !q.front()->phase)) {   // between images
            fresh = false;
            loading = true;
            step = new Step;
            step->id = next_id++;
            step->wave = -1;
            step->t0 = now_ns();
            add_job(step, host, K_LOAD, -1)->cpu = [this, list = want](Job&, int) {
                string why;
                const size_t n = m.lora_bytes(list);
                m.loras(list, why);
                printf("LoRAs: %s\n", why.empty() ? (to_string(n >> 20) + " MiB").c_str() : why.c_str());
                lora_note = "{\"bytes\":" + to_string(n == SIZE_MAX ? 0 : n) + ",\"room\":" + to_string(m.lora_room()) + ",\"steps\":" +
                            to_string(m.distilled) + ",\"error\":\"" + Config::esc(why) + "\"}";
            };
            submit(step);
            return;
        }

        if (step || q.empty())
            return;

        Task& t = *q.front();
        step = new Step;
        step->id = next_id++;
        step->wave = -1;
        step->t0 = now_ns();
        if (!t.phase && !planned) {
            t.t0 = step->t0;
            add_job(step, host, K_ITEXT, -1)->cpu = [this, &t](Job&, int) { pieces = m.plan(t); };
            submit(step);
            return;
        }

        if (t.phase)
            pieces = m.plan(t);
        vector<Job*> jobs, copies;   // copies: those the next compute piece waits for
        Job* last = nullptr;         // the last compute piece
        for (Piece& p : pieces) {
            Job* j = add_job(step, lane, p.kind, p.layer, p.stream);
            j->gpu = [run = std::move(p.run)](Job&, void* st) { run((cudaStream_t)st); };
            j->aux = p.bytes;
            jobs.push_back(j);
            if (p.stream) {
                j->what = C_WEIGHTS;
                if (p.after >= 0)
                    edge(jobs[p.after], j);
                copies.push_back(j);
                continue;
            }

            if (last)
                edge(last, j);
            for (Job* c : copies) {   // once it is done: launched before, the language model's kernels would wait behind it
                j->wait++;
                c->on_done.push_back(j);
            }
            last = j;
            copies.clear();
        }

        pieces.clear();
        submit(step);
    }

    // its step is over, at te. True: what it has in memory changed
    bool done(uint64_t te) {
        step = nullptr;
        if (loading) {
            loading = false;
            net.send(F_LORAS, lora_note.data(), lora_note.size());
            return true;
        }

        Task& t = *q.front();
        planned = !t.phase && !planned;
        if (planned)
            return false;

        const uint8_t* rgb = m.picture(t);
        const bool last = t.phase + 1 == m.phases(t);
        if (!t.dream || last)
            answer(t, t.dream ? DREAM : last ? DONE : rgb ? PREVIEW : STEP, rgb);
        if (last) {
            if (!t.dream)
                printf("image %u: %d x %d, %zu prompt tokens, %d steps in %.2f s\n", t.id, t.w, t.h, t.prompt.size(), t.steps, (te - t.t0) / 1e9);
            q.pop_front();
        } else {
            t.phase++;
        }

        return false;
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
