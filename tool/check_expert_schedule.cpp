#include "../rt/qfn.h"
#include <cassert>

Glue g_glue;

void check(int chunks) {
    CpuPool pool;
    pool.q[0].resize(1);
    pool.q[1].resize(1);
    CpuLane cpu(0, "CPU", &pool, 0, 32), io(1, "IO", &pool, 0, 1);
    TensorCache tc;
    ExpertCache cache;
    cache.domains({ &cpu }, 0);
    cache.io = &io;
    cache.full = true;
    qfn::Model model(tc, nullptr, &cpu, &cache, 0, 1, 1);
    qfn::Pipe pipe;
    auto mo = make_shared<qfn::Model::Moe>();
    mo->C = mo->Cd = chunks;   // as many down chunks as gate / up ones
    mo->used = { 0, 1 };
    mo->u0 = { 0, 2 };
    mo->ord = { 0, 1 };
    mo->rows.resize(qfn::Model::NE);   // as routing() does
    mo->rows[0] = { { 0, .25f } };
    mo->rows[1] = { { 0, .5f } };
    vector<float> out0(qfn::Model::D, 2), out1(qfn::Model::D, 3);
    mo->out = { out0.data(), out1.data() };
    vector<float> output(qfn::Model::D, -1);
    model.hyr = output.data();
    Step step;
    Job* ready = add_job(&step, &cpu, K_ROUTE, 0);
    pipe.cpu_experts(&step, &model, mo, 0, 1, ready);
    step.left = (int)step.jobs.size();
    complete(ready);
    auto take = [&](Job* j) {
        auto& q = pool.q[0][0];
        auto it = std::find_if(q.begin(), q.end(), [j](auto& v) { return v.j == j; });
        assert(it != q.end());
        q.erase(it);
    };

    if (chunks == 1) {
        assert(pool.q[0][0].size() == 1);
        Job* ex = pool.q[0][0].front().j;
        assert(ex->items == 2);
        take(ex);
        complete(ex);
    } else {
        assert(pool.q[0][0].size() == 1);
        Job* gu = pool.q[0][0].front().j;
        take(gu);
        for (int i = 0; i < chunks; i++)
            release(mo->down[0]);
        assert(pool.q[0][0].size() == 1 && pool.q[0][0].front().j == mo->down[0]);
        assert(mo->down[1]->wait == chunks);
        take(mo->down[0]);
        model.reduce_ready(*mo, 1, 0);
        assert(std::all_of(output.begin(), output.end(), [](float v) { return v == -1; }));
        for (int i = 0; i < chunks; i++)
            release(mo->down[1]);
        take(mo->down[1]);
        complete(gu);
        bool early = false;
        for (int k = 0; k < chunks; k++) {
            if (k)
                model.reduce_ready(*mo, 1, k);
            model.reduce_ready(*mo, 1, k);
            early |= k + 1 < chunks && std::any_of(output.begin(), output.end(), [](float v) { return v == 2; });
        }

        assert(early);
        for (auto& c : mo->columns)
            assert(c == 0);
        complete(mo->down[0]);
        complete(mo->down[1]);
    }
    while (!pool.q[0][0].empty()) {
        Job* j = pool.q[0][0].front().j;
        take(j);
        for (int i = 0; i < j->items; i++)
            j->cpu(*j, i);
        complete(j);
    }

    assert(step.left == 0);
    assert(std::all_of(output.begin(), output.end(), [](float v) { return v == 2; }));
    lock_guard lock(g_inbox.mu);
    assert(g_inbox.done.back() == &step);
    g_inbox.done.clear();
}

struct TestGpu : Lane {
    vector<Job*> ready;
    TestGpu() { device = 0; }
    void push(Job* j) override { ready.push_back(j); }
    void start(Job* j) {
        auto it = std::find(ready.begin(), ready.end(), j);
        assert(it != ready.end());
        ready.erase(it);
        launched(j);
    }

    void finish(Job* j) {
        start(j);
        complete(j);
    }
};

void check_upload(int misses, int min_rows, bool resident_first, int tokens) {
    TestGpu gpu;
    CpuPool pool;
    pool.q[0].resize(1);
    pool.q[1].resize(1);
    CpuLane cpu(0, "CPU", &pool, 0, 1), io(1, "IO", &pool, 0, 1);
    TensorCache tc;
    ExpertCache cache;
    cache.domains({ &cpu }, 0);
    cache.io = &io;
    cache.full = cache.upload = cache.gate[0].held = true;
    auto& layer = cache.L[0];
    layer.bytes = 64;
    layer.ex = { 0 };
    layer.slot[0] = 0;
    qfn::Model model(tc, nullptr, &cpu, &cache, 0, 1, 1);
    vector<int> ids(tokens * qfn::Model::TOPK), pos(ids.size()), map(qfn::Model::NE), full(qfn::Model::NE);
    vector<float> weights(ids.size(), .1f), input(tokens * qfn::Model::D);
    if (misses & 1) {
        ids[0] = 1;
        pos[0] = -1;
    }

    if (misses & 2)
        for (int i = 1; i <= 8; i++) {
            ids[i] = i <= 4 ? 2 : 3;
            pos[i] = -1;
        }
    model.hids = ids.data();
    model.hpos = pos.data();
    model.hwts = weights.data();
    model.hxf = input.data();
    model.expert_map = map.data();
    model.expert_full = full.data();
    qfn::Pipe pipe;
    Step step;
    Job* route = add_job(&step, &gpu, K_ROUTE, 0);
    Job* combine = pipe.upload_experts(&step, &model, 0, tokens, route, min_rows);
    Job *copy = nullptr, *resident = nullptr;
    for (auto& j : step.jobs) {
        if (j->lane == &gpu && j->kind == K_COPY)
            copy = j.get();
        if (j->lane == &gpu && j->kind == K_EXPERTS)
            resident = j.get();
    }

    auto finish_cpu = [&] {
        Job* j = pool.q[0][0].front().j;
        pool.q[0][0].pop_front();

        // Exercise routing and slot selection; numerical kernels and transfers are checked by goldens.
        if (j->kind == K_ROUTE)
            j->cpu(*j, 0);
        complete(j);
    };

    submit(&step);
    gpu.finish(route);
    if (resident_first)
        gpu.finish(resident);
    else
        gpu.start(resident);
    gpu.finish(copy);
    if (!pool.q[0][0].empty() && pool.q[0][0].front().j->kind == K_ROUTE)
        finish_cpu();
    const bool cpu_miss = (misses & 1) && min_rows > 1;
    if (cpu_miss) {
        assert(std::any_of(pool.q[0][0].begin(), pool.q[0][0].end(), [](auto& v) { return v.j->kind == K_EXPERTS; }));
        assert(std::find(gpu.ready.begin(), gpu.ready.end(), combine) == gpu.ready.end());
    }

    if (!resident_first) {
        while (!pool.q[0][0].empty()) {
            assert(pool.q[0][0].front().j->kind != K_ROUTE);
            finish_cpu();
        }

        assert(layer.slot[0] == 0 && layer.slot[1] == -1 && layer.slot[2] == -1);
        const bool uploads = (misses & 2) || ((misses & 1) && min_rows == 1);
        assert(uploads || tokens > 4 ? gpu.ready.empty() : gpu.ready.size() == 1 && gpu.ready.front() == combine);
        complete(resident);
    }
    while (!pool.q[0][0].empty() || !gpu.ready.empty()) {
        if (!pool.q[0][0].empty())
            finish_cpu();
        else
            gpu.finish(gpu.ready.front());
    }

    assert(step.left == 0 && !cache.gate[0].held);
    assert((layer.slot[3] >= 0) == bool(misses & 2));
    lock_guard lock(g_inbox.mu);
    assert(g_inbox.done.size() == 1 && g_inbox.done.front() == &step);
    g_inbox.done.clear();
}

int main() {
    g_glue = glue_base();
    for (int chunks : { 1, 2, 5, 10 })
        check(chunks);
    for (int misses = 0; misses < 4; misses++)
        for (int min_rows : { 1, 2 })
            for (bool resident_first : { false, true })
                for (int tokens : { 2, 4, 8 })
                    check_upload(misses, min_rows, resident_first, tokens);
    puts("Expert scheduling: independent CPU phases, CPU/GPU overlap and safe slot reuse passed.");
}
