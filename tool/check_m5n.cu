// Standalone GPU checks of Mistral 5 Nano's ops (rt/m5n.cu) against straightforward host versions of rt/m5n_ops.h's
// semantics, on random inputs. Errors are the largest absolute difference, and that over the largest reference value.
#include "../rt/m5n_ops.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        auto e = (x);                                                                                                                      \
        if (e != cudaSuccess) {                                                                                                            \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e));                                                                        \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)

constexpr int D = 3072, DR = 3 * D, GH = 24, GK = 128, GV = 64, GN = 3, AH = 16, AD = 256, IH = 4, ID = 128, NSEL = 2048;
constexpr int NE = 512, MK = 10, DL = 768;
int failures = 0;
std::mt19937 rng(1);

double nrm(double s = 1) {
    return std::normal_distribution<double>(0, s)(rng);
}
double uni(double a, double b) {
    return std::uniform_real_distribution<double>(a, b)(rng);
}
vector<float> randn(size_t n, double s = 1) {
    vector<float> v(n);
    for (auto& x : v)
        x = (float)nrm(s);
    return v;
}
vector<float> randu(size_t n, double a, double b) {
    vector<float> v(n);
    for (auto& x : v)
        x = (float)uni(a, b);
    return v;
}

template <class T> T* alloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}
template <class T> T* up(const vector<T>& v) {
    T* p = alloc<T>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> vector<T> down(const T* p, size_t n) {
    vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

struct Err {
    double abs = 0, ref = 0;
    void add(double got, double want) {
        abs = std::max(abs, std::isnan(got) ? INFINITY : fabs(got - want));
        ref = std::max(ref, fabs(want));
    }
    double rel() const { return abs / std::max(ref, 1e-30); }
};

// tol on the error over the largest reference value
void result(const char* name, const Err& e, double tol) {
    const bool ok = e.rel() <= tol;
    printf("%-44s max abs %.3e  rel %.3e  (tol %.0e) %s\n", name, e.abs, e.rel(), tol, ok ? "ok" : "FAIL");
    failures += !ok;
}
void count(const char* name, long bad, long of) {
    printf("%-44s %ld of %ld differ %s\n", name, bad, of, bad ? "FAIL" : "ok");
    failures += bad != 0;
}

double sig(double x) {
    return 1 / (1 + exp(-x));
}

// element formats (0 / KV_F32 f32, 1 / KV_F16 f16, 2 / KV_BF16 bf16, 3 / KV_E4M3 e4m3) on the host
int fbytes(int f) {
    return f == 3 ? 1 : f ? 2 : 4;
}
void fput(void* p, size_t i, int f, float v) {
    if (f == 3)
        ((__nv_fp8_e4m3*)p)[i] = __nv_fp8_e4m3(v);
    else if (f == 1)
        ((__half*)p)[i] = __float2half(v);
    else if (f == 2)
        ((__nv_bfloat16*)p)[i] = __float2bfloat16(v);
    else
        ((float*)p)[i] = v;
}
float fget(const void* p, size_t i, int f) {
    return f == 3 ? float(((const __nv_fp8_e4m3*)p)[i]) : f == 1 ? __half2float(((const __half*)p)[i]) : f == 2 ? __bfloat162float(((const __nv_bfloat16*)p)[i]) : ((const float*)p)[i];
}
float fround(float v, int f) {
    char b[4];
    fput(b, 0, f, v);
    return fget(b, 0, f);
}

// ---- the wide residual, the gate norm, layer norm

void residual() {
    const int T = 5;
    const float eps = 1e-5f;
    auto R = randn((size_t)T * DR), lg = randu(3, -3, 3), w = randu(D, .4, 2.3), y = randn((size_t)T * D), y2 = randn((size_t)T * D);
    auto wl = randu(3, -6, 2), rl = randu(3, -2, 5);
    float *dR = up(R), *dlg = up(lg), *dw = up(w), *dy = up(y), *dy2 = up(y2), *dwl = up(wl), *drl = up(rl), *dout = alloc<float>(T * D);
    m5n_read(dR, dlg, dw, eps, dout, T, 0);
    auto out = down(dout, (size_t)T * D);
    Err e;
    for (int t = 0; t < T; t++) {
        vector<double> m(D);
        double ss = 0;
        for (int i = 0; i < D; i++) {
            for (int s = 0; s < 3; s++)
                m[i] += sig(lg[s]) * R[(size_t)t * DR + s * D + i];
            ss += m[i] * m[i];
        }
        const double rs = 1 / sqrt(ss / D + eps);
        for (int i = 0; i < D; i++)
            e.add(out[(size_t)t * D + i], m[i] * rs * w[i]);
    }
    result("m5n_read", e, 1e-5);

    const vector<int> idx = { 3, 0, 4 };   // the MTP's rows: m5n_read of R's rows by index
    int* didx = up(idx);
    m5n_read_rows(dR, didx, dlg, dw, eps, dout, (int)idx.size(), 0);
    auto rows = down(dout, idx.size() * D);
    long bad = 0;
    for (size_t r = 0; r < idx.size(); r++)
        for (int i = 0; i < D; i++)
            bad += rows[r * D + i] != out[(size_t)idx[r] * D + i];
    count("m5n_read_rows", bad, (long)(idx.size() * D));

    const int NV = 7;   // the chain's draft embeddings: Q8_0 rows (an f16 scale, 32 int8 a block) by id
    vector<uint8_t> tab((size_t)NV * D / 32 * 34);
    for (size_t b = 0; b < tab.size() / 34; b++) {
        *(__half*)&tab[b * 34] = __float2half((float)uni(.001, .02));
        for (int k = 0; k < 32; k++)
            tab[b * 34 + 2 + k] = (uint8_t)(int8_t)std::uniform_int_distribution<int>(-127, 127)(rng);
    }
    const vector<int> ids = { 6, 2, 2, 0 };
    uint8_t* dtab = up(tab);
    int* dids = up(ids);
    float* demb = alloc<float>(ids.size() * D);
    m5n_embed_q8(dtab, dids, (int)ids.size(), demb, 0);
    auto emb = down(demb, ids.size() * D);
    Err ee;
    for (size_t r = 0; r < ids.size(); r++)
        for (int i = 0; i < D; i++) {
            const uint8_t* b = &tab[((size_t)ids[r] * D + i) / 32 * 34];
            ee.add(emb[r * D + i], (double)__half2float(*(const __half*)b) * (int8_t)b[2 + i % 32]);
        }
    result("m5n_embed_q8", ee, 1e-6);

    for (int with2 = 0; with2 < 2; with2++) {
        CK(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
        m5n_write(dR, dy, with2 ? dy2 : nullptr, dwl, drl, T, 0);
        auto R1 = down(dR, R.size());
        Err ew;
        for (int t = 0; t < T; t++)
            for (int s = 0; s < 3; s++)
                for (int i = 0; i < D; i++) {
                    const size_t x = (size_t)t * DR + s * D + i;
                    const double u = y[(size_t)t * D + i] + (with2 ? y2[(size_t)t * D + i] : 0.);
                    ew.add(R1[x], R[x] * (1 - .1 * sig(-rl[s])) + 2 * sig(wl[s]) * u);
                }
        result(with2 ? "m5n_write (y + y2)" : "m5n_write (y)", ew, 1e-6);
    }
}

void gate_norm() {
    const int T = 7;
    const float eps = 1e-5f;
    auto o = randn((size_t)T * GH * GV), z = randn((size_t)T * GH * GV, 2), w = randu(GH * GV, .4, 2.3);
    float *dO = up(o), *dz = up(z), *dw = up(w), *dy = alloc<float>(o.size());
    for (int inplace = 0; inplace < 2; inplace++) {
        m5n_gate_norm(dO, dz, dw, eps, inplace ? dO : dy, T, 0);
        auto y = down(inplace ? dO : dy, o.size());
        Err e;
        for (int r = 0; r < T * GH; r++) {
            double x[GV], ss = 0;
            for (int i = 0; i < GV; i++) {
                const double zz = z[(size_t)r * GV + i];
                x[i] = o[(size_t)r * GV + i] * zz * sig(zz);
                ss += x[i] * x[i];
            }
            const double rs = 1 / sqrt(ss / GV + eps);
            for (int i = 0; i < GV; i++)
                e.add(y[(size_t)r * GV + i], x[i] * rs * w[r % GH * GV + i]);
        }
        result(inplace ? "m5n_gate_norm (in place)" : "m5n_gate_norm", e, 1e-5);
    }
}

void layernorm() {
    for (int n : { 128, 3072 }) {
        const int rows = n == 128 ? 9 : 3;
        const float eps = 1e-6f;
        auto x = randn((size_t)rows * n, 2), w = randu(n, .5, 1.5), b = randn(n, .3);
        for (auto& v : x)
            v += 3;
        float *dx = up(x), *dw = up(w), *db = up(b), *dy = alloc<float>(x.size());
        for (int inplace = 0; inplace < 2; inplace++) {
            if (inplace)
                CK(cudaMemcpy(dy, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            m5n_layernorm(inplace ? dy : dx, dw, db, dy, rows, n, eps, 0);
            auto y = down(dy, x.size());
            Err e;
            for (int r = 0; r < rows; r++) {
                double mean = 0, var = 0;
                for (int i = 0; i < n; i++)
                    mean += x[(size_t)r * n + i] / n;
                for (int i = 0; i < n; i++)
                    var += (x[(size_t)r * n + i] - mean) * (x[(size_t)r * n + i] - mean) / n;
                for (int i = 0; i < n; i++)
                    e.add(y[(size_t)r * n + i], (x[(size_t)r * n + i] - mean) / sqrt(var + eps) * w[i] + b[i]);
            }
            char name[64];
            snprintf(name, sizeof(name), "m5n_layernorm n %d%s", n, inplace ? " (in place)" : "");
            result(name, e, 1e-5);
        }
    }
}

// ---- gated delta product: segments of different lengths over 5 slots, two of them MTP chains of 4 buffers, one with 2;
// three segments with checkpoints

void gdp() {
    struct Seg {
        int slot, n, sbuf, ckpt;
    };
    const Seg sg[] = { { 0, 4, 2, 0 }, { 2, 2, 1, 0 }, { 4, 37, 0, -1 }, { 1, 3, 0, 1 }, { 3, 1, 0, -1 } };
    const int nseg = 5, nslot = 5, n2 = 3, nc = 2, nb = 4;
    auto hm = make_unique<Meta>();
    Meta& m = *hm;
    meta_init(m);
    m.n2 = n2, m.nc = nc, m.nb = nb, m.nseg = nseg, m.T = 0;
    for (int s = 0; s < nseg; s++) {
        m.s0[s] = m.T, m.sn[s] = sg[s].n, m.sslot[s] = sg[s].slot, m.sbuf[s] = sg[s].sbuf, m.ckpt[s] = sg[s].ckpt, m.poff[s] = 0;
        for (int i = 0; i < sg[s].n; i++, m.T++)
            m.pos[m.T] = 100 + i, m.slot[m.T] = sg[s].slot, m.tseg[m.T] = s;
    }
    const int T = m.T, nbuf = (int)sbuf_first(nslot, n2, nc, nb);
    const size_t SS = (size_t)GH * GK * GV, stride = SS + 32;

    auto unit = [](vector<float>& x, int hd) {
        for (size_t r = 0; r < x.size() / hd; r++) {
            double ss = 0;
            for (int i = 0; i < hd; i++)
                ss += (double)x[r * hd + i] * x[r * hd + i];
            for (int i = 0; i < hd; i++)
                x[r * hd + i] = (float)(x[r * hd + i] / sqrt(ss));
        }
    };
    auto q = randn((size_t)T * GH * GK), k = randn((size_t)T * GH * GN * GK), v = randn((size_t)T * GH * GN * GV);
    auto a = randn((size_t)T * GH, 1.5), b = randn((size_t)T * GH * GN, 1.5), A_log = randu(GH, -2, 1), dtb = randu(GH, -1, 1);
    unit(q, GK);
    unit(k, GK);
    for (int i = 0; i < 12; i++)
        a[(size_t)rng() % a.size()] = 25;   // softplus's linear range
    float *dq = up(q), *dk = up(k), *dv = up(v), *da = up(a), *db = up(b), *dA = up(A_log), *ddt = up(dtb), *dy = alloc<float>((size_t)T * GH * GV);
    Meta* dm = alloc<Meta>(1);
    CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
    auto S0 = randn(nbuf * stride, .3);

    for (int f = 0; f < 3; f++) {
        vector<uint8_t> hs(nbuf * stride * fbytes(f));
        for (size_t i = 0; i < nbuf * stride; i++)
            fput(hs.data(), i, f, S0[i]);
        void* dS = up(hs);
        m5n_gdp(dq, dk, dv, da, db, dA, ddt, dS, f, stride, dy, T, dm, 0);
        CK(cudaDeviceSynchronize());
        auto y = down(dy, (size_t)T * GH * GV);
        auto hs1 = down((uint8_t*)dS, hs.size());

        // the reference: the buffers as they should be after the step (untouched ones as they were)
        vector<double> want(nbuf * stride);
        vector<char> exact(nbuf * stride, 1);
        for (size_t i = 0; i < want.size(); i++)
            want[i] = fget(hs.data(), i, f);
        Err ey, es;
        for (int s = 0; s < nseg; s++) {
            const int slot = sg[s].slot, cnt = sbuf_count(slot, n2, nc, nb);
            const size_t first = sbuf_first(slot, n2, nc, nb);
            auto buf = [&](int ahead) { return (first + (sg[s].sbuf + ahead) % cnt) * stride; };
            vector<double> St(SS);
            for (size_t i = 0; i < SS; i++)
                St[i] = want[buf(0) + i];
            for (int t = m.s0[s]; t < m.s0[s] + m.sn[s]; t++) {
                for (int h = 0; h < GH; h++) {
                    double* M = &St[(size_t)h * GK * GV];   // [k][v]
                    const double xa = a[(size_t)t * GH + h] + dtb[h], sp = xa > 20 ? xa : log1p(exp(xa));
                    const double decay = exp(-exp((double)A_log[h]) * sp);
                    for (int x = 0; x < GN; x++) {
                        const float* kk = &k[(((size_t)t * GH + h) * GN + x) * GK];
                        const float* vv = &v[(((size_t)t * GH + h) * GN + x) * GV];
                        const double beta = sig(b[((size_t)t * GH + h) * GN + x]);
                        if (!x)
                            for (int i = 0; i < GK * GV; i++)
                                M[i] *= decay;
                        for (int j = 0; j < GV; j++) {
                            double mem = 0;
                            for (int i = 0; i < GK; i++)
                                mem += M[i * GV + j] * kk[i];
                            const double e = beta * (vv[j] - mem);
                            for (int i = 0; i < GK; i++)
                                M[i * GV + j] += kk[i] * e;
                        }
                    }
                    for (int j = 0; j < GV; j++) {
                        double o = 0;
                        for (int i = 0; i < GK; i++)
                            o += M[i * GV + j] * q[((size_t)t * GH + h) * GK + i];
                        ey.add(y[((size_t)t * GH + h) * GV + j], o / sqrt((double)GK));
                    }
                }

                const int kq = t - m.s0[s] - sg[s].ckpt;
                const bool last = t == m.s0[s] + m.sn[s] - 1;
                if (last || (sg[s].ckpt >= 0 && kq >= 0))
                    for (size_t i = 0; i < SS; i++) {
                        const size_t x = buf(last ? 0 : kq + 1) + i;
                        want[x] = St[i];
                        exact[x] = 0;
                    }
            }
        }

        long changed = 0;
        for (size_t i = 0; i < want.size(); i++) {
            const double got = fget(hs1.data(), i, f);
            if (exact[i])
                changed += got != want[i];
            else
                es.add(got, want[i]);
        }

        char name[64];
        snprintf(name, sizeof(name), "m5n_gdp y, state format %d", f);
        result(name, ey, 2e-5);
        snprintf(name, sizeof(name), "m5n_gdp state and checkpoints, format %d", f);
        result(name, es, f == 0 ? 2e-5 : f == 1 ? 1e-3 : 8e-3);
        snprintf(name, sizeof(name), "m5n_gdp untouched state, format %d", f);
        count(name, changed, (long)want.size());
        CK(cudaFree(dS));
    }
}

// ---- sparse MQA and its indexer: four sequences in pages of their own (shuffled page numbers), the last with all index
// keys alike (every score a tie)

struct Seq {
    int ctx;
    vector<int> pages;
    vector<float> K, V, IK;
};

struct Step {
    const char* name;
    vector<std::array<int, 3>> segs;   // sequence, first position, tokens
};

void step_meta(Meta& m, const vector<Seq>& sq, const vector<std::array<int, 3>>& segs) {
    meta_init(m);
    m.T = 0;
    m.nseg = (int)segs.size();
    for (int s = 0; s < m.nseg; s++) {
        const auto [id, p0, n] = segs[s];
        m.s0[s] = m.T, m.sn[s] = n, m.sslot[s] = id, m.sbuf[s] = 0, m.ckpt[s] = -1, m.poff[s] = m.npages;
        for (int p : sq[id].pages)
            m.page[m.npages++] = p;
        for (int i = 0; i < n; i++, m.T++)
            m.pos[m.T] = p0 + i, m.slot[m.T] = id, m.tseg[m.T] = s;
    }
}

void attention() {
    vector<Seq> sq(4);
    const int ctxs[4] = { 2600, 1500, 2049, 2300 };
    int npage = 0;
    for (int i = 0; i < 4; i++)
        npage += (ctxs[i] + KP - 1) / KP;
    vector<int> perm(npage + 5);   // a few pages nobody uses
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int i = 0, n = 0; i < 4; i++) {
        Seq& s = sq[i];
        s.ctx = ctxs[i];
        for (int p = 0; p < (s.ctx + KP - 1) / KP; p++)
            s.pages.push_back(perm[n++]);
        s.K = randn((size_t)s.ctx * AD);
        s.V = randn((size_t)s.ctx * AD);
        s.IK = randn((size_t)s.ctx * ID);
        if (i == 3)
            for (int p = 1; p < s.ctx; p++)
                std::copy(s.IK.begin(), s.IK.begin() + ID, s.IK.begin() + (size_t)p * ID);
    }
    const size_t pool = perm.size() * M5N_PAGE;

    const vector<Step> steps = {
        { "T 1", { { 0, 2599, 1 } } },
        { "T 4", { { 0, 2599, 1 }, { 1, 1499, 1 }, { 2, 2048, 1 }, { 3, 2299, 1 } } },
        { "T 8", { { 0, 2597, 3 }, { 1, 1498, 2 }, { 2, 2046, 3 } } },
        { "T 40", { { 2, 2009, 40 } } },
        { "T 100", { { 3, 2250, 50 }, { 1, 1400, 50 } } },
        { "T 300", { { 0, 2450, 150 }, { 1, 1400, 100 }, { 2, 1999, 50 } } },
    };
    const int QC = 64, cap = 4096, TM = 300;
    auto hm = make_unique<Meta>();
    Meta& m = *hm;
    Meta* dm = alloc<Meta>(1);
    float *dk = alloc<float>(MTX * AD), *dv = alloc<float>(MTX * AD), *dik = alloc<float>(MTX * ID);
    float *dq = alloc<float>(TM * AH * AD), *diq = alloc<float>(TM * IH * ID), *diw = alloc<float>(TM * IH), *dout = alloc<float>(TM * AH * AD);
    float *dsc = alloc<float>((size_t)QC * cap), *dpart = alloc<float>(M5N_PART);
    int* dsel = alloc<int>(TM * NSEL);

    for (int kvt : { KV_F16, KV_BF16, KV_F32, KV_E4M3 }) {
        void* pages = alloc<uint8_t>(pool * kv_bytes(kvt));
        CK(cudaMemset(pages, 0xff, pool * kv_bytes(kvt)));

        // the pages, through m5n_kv_put: each sequence in chunks of up to MTX positions
        auto put = [&](int T) {
            vector<float> k((size_t)T * AD), v((size_t)T * AD), ik((size_t)T * ID);
            for (int t = 0; t < T; t++) {
                const Seq& s = sq[m.slot[t]];
                std::copy_n(&s.K[(size_t)m.pos[t] * AD], AD, &k[(size_t)t * AD]);
                std::copy_n(&s.V[(size_t)m.pos[t] * AD], AD, &v[(size_t)t * AD]);
                std::copy_n(&s.IK[(size_t)m.pos[t] * ID], ID, &ik[(size_t)t * ID]);
            }
            CK(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dik, ik.data(), ik.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
            m5n_kv_put(dk, dv, dik, pages, kvt, T, dm, 0);
        };
        for (int i = 0; i < 4; i++)
            for (int p0 = 0; p0 < sq[i].ctx; p0 += MTX) {
                step_meta(m, sq, { { i, p0, std::min(MTX, sq[i].ctx - p0) } });
                put(m.T);
            }
        // what the pages hold, per sequence (the references read these)
        auto hp = down((uint8_t*)pages, pool * kv_bytes(kvt));
        vector<vector<float>> PK(4), PV(4), PI(4);
        long bad = 0, all = 0;
        for (int i = 0; i < 4; i++) {
            const Seq& s = sq[i];
            PK[i].resize((size_t)s.ctx * AD), PV[i].resize((size_t)s.ctx * AD), PI[i].resize((size_t)s.ctx * ID);
            for (int p = 0; p < s.ctx; p++, all += 2 * AD + ID) {
                const size_t pg = s.pages[p / KP] * M5N_PAGE, row = pg + (size_t)(p % KP) * 2 * AD;
                for (int d = 0; d < AD; d++) {
                    PK[i][(size_t)p * AD + d] = fget(hp.data(), row + d, kvt);
                    PV[i][(size_t)p * AD + d] = fget(hp.data(), row + AD + d, kvt);
                    bad += PK[i][(size_t)p * AD + d] != fround(s.K[(size_t)p * AD + d], kvt);
                    bad += PV[i][(size_t)p * AD + d] != fround(s.V[(size_t)p * AD + d], kvt);
                }
                for (int d = 0; d < ID; d++) {
                    PI[i][(size_t)p * ID + d] = fget(hp.data(), pg + (size_t)KP * 2 * AD + (size_t)(p % KP) * ID + d, kvt);
                    bad += PI[i][(size_t)p * ID + d] != fround(s.IK[(size_t)p * ID + d], kvt);
                }
            }
        }
        char name[96];
        snprintf(name, sizeof(name), "m5n_kv_put, KV format %d", kvt);
        count(name, bad, all);

        Err esc, eat;
        long selbad = 0, selall = 0, refdiff = 0;
        for (const Step& stp : steps) {
            step_meta(m, sq, stp.segs);
            const int T = m.T;
            put(T);   // the step's own rows (the same values)
            auto q = randn((size_t)T * AH * AD, 2), iq = randn((size_t)T * IH * ID), iw = randu((size_t)T * IH, .05, 1);
            for (int t = 0; t < T; t++)
                for (int h = 0; h < IH; h++)
                    iw[t * IH + h] *= (t % 3 == 2 && h == 1 ? -1.f : 1.f) / sqrtf(512.f);
            CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(diq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(diw, iw.data(), iw.size() * 4, cudaMemcpyHostToDevice));

            // the indexer, in chunks of queries as the layer runs it: its scores against the host's, its picks against the
            // best 2048 of those same scores (ties: the lower position)
            vector<int> sel(T * NSEL, -1);
            for (int t0 = 0; t0 < T; t0 += QC) {
                const int nq = std::min(QC, T - t0);
                m5n_idx_score(diq, diw, pages, kvt, dsc, cap, t0, nq, dm, 0);
                auto sc = down(dsc, (size_t)nq * cap);
                m5n_idx_top(dsc, cap, dsel, t0, nq, dm, 0);
                auto sl = down(dsel + t0 * NSEL, (size_t)nq * NSEL);
                for (int qi = 0; qi < nq; qi++) {
                    const int t = t0 + qi, p = m.pos[t];
                    if (p < NSEL)
                        continue;
                    const float* ik = PI[m.slot[t]].data();
                    vector<double> ref(p + 1);
                    for (int j = 0; j <= p; j++) {
                        for (int h = 0; h < IH; h++) {
                            double dot = 0;
                            for (int d = 0; d < ID; d++)
                                dot += (double)iq[((size_t)t * IH + h) * ID + d] * ik[(size_t)j * ID + d];
                            ref[j] += iw[t * IH + h] * std::max(dot, 0.);
                        }
                        esc.add(sc[(size_t)qi * cap + j], ref[j]);
                    }

                    auto order = [](const float* x, int n) {   // by the floats' order keys, as the GPU (-0 below +0)
                        auto key = [x](int i) {
                            uint32_t u;
                            memcpy(&u, &x[i], 4);
                            return u & 0x80000000u ? ~u : u | 0x80000000u;
                        };
                        vector<int> o(n);
                        std::iota(o.begin(), o.end(), 0);
                        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return key(a) > key(b); });
                        o.resize(NSEL);
                        std::sort(o.begin(), o.end());
                        return o;
                    };
                    auto want = order(&sc[(size_t)qi * cap], p + 1);
                    for (int i = 0; i < NSEL; i++)
                        selbad += sl[(size_t)qi * NSEL + i] != want[i];
                    selall += NSEL;
                    vector<float> rf(p + 1);
                    for (int j = 0; j <= p; j++)
                        rf[j] = (float)ref[j];
                    auto wr = order(rf.data(), p + 1);
                    for (int i = 0; i < NSEL; i++)
                        refdiff += !std::binary_search(want.begin(), want.end(), wr[i]);
                    std::copy_n(&sl[(size_t)qi * NSEL], NSEL, &sel[(size_t)t * NSEL]);
                    if (m.slot[t] == 3)   // all scores tie: the first 2048 positions
                        for (int i = 0; i < NSEL; i++)
                            selbad += sel[(size_t)t * NSEL + i] != i;
                }
            }

            // attention over the positions the indexer kept (or all up to pos); of long steps every 5th token, each segment's
            // last and those at 2047 and 2048
            m5n_attn(dq, pages, dsel, kvt, dout, dpart, T, dm, 0);
            auto out = down(dout, (size_t)T * AH * AD);
            for (int t = 0; t < T; t++) {
                const int p = m.pos[t];
                if (T > 40 && t % 5 && t != m.s0[m.tseg[t]] + m.sn[m.tseg[t]] - 1 && p != NSEL - 1 && p != NSEL)
                    continue;
                const float *Kp = PK[m.slot[t]].data(), *Vp = PV[m.slot[t]].data();
                vector<int> keys;
                if (p < NSEL)
                    for (int j = 0; j <= p; j++)
                        keys.push_back(j);
                else
                    keys.assign(&sel[(size_t)t * NSEL], &sel[(size_t)t * NSEL] + NSEL);
                for (int h = 0; h < AH; h++) {
                    const float* qh = &q[((size_t)t * AH + h) * AD];
                    vector<double> w(keys.size());
                    double mx = -1e300, sum = 0;
                    for (size_t i = 0; i < keys.size(); i++) {
                        double dot = 0;
                        for (int d = 0; d < AD; d++)
                            dot += (double)qh[d] * Kp[(size_t)keys[i] * AD + d];
                        w[i] = dot / 16;
                        mx = std::max(mx, w[i]);
                    }
                    for (auto& x : w)
                        sum += x = exp(x - mx);
                    double o[AD] = {};
                    for (size_t i = 0; i < keys.size(); i++)
                        for (int d = 0; d < AD; d++)
                            o[d] += w[i] * Vp[(size_t)keys[i] * AD + d];
                    for (int d = 0; d < AD; d++)
                        eat.add(out[((size_t)t * AH + h) * AD + d], o[d] / sum);
                }
            }

            snprintf(name, sizeof(name), "m5n_attn %s, KV format %d", stp.name, kvt);
            result(name, eat, 4e-3);   // f16 q, K, V and weights on the tensor cores
            eat = {};
        }

        snprintf(name, sizeof(name), "m5n_idx_score, KV format %d", kvt);
        result(name, esc, 2e-6);
        snprintf(name, sizeof(name), "m5n_idx_top, KV format %d", kvt);
        count(name, selbad, selall);
        printf("%-44s %ld of %ld (near ties)\n", "  picks unlike the host scores'", refdiff, selall);
        CK(cudaFree(pages));
    }
}

// ---- FFN: routing on a fake residency table (every 4th expert not resident), the plan, gather, latent norm, relu2

void ffn() {
    vector<int> slot(NE);
    for (int e = 0; e < NE; e++)
        slot[e] = e % 4 == 3 ? -1 : (e * 7) % 600;
    int* dslot = up(slot);
    const float scale = 3.16f, eps = 1e-5f;
    for (int T : { 1, 5, 300, MTX }) {
        // 12 experts' bias the same and above the rest: token 0 (all logits alike) and token 1 (theirs alike) pick tied keys,
        // so the lowest 10 of the 12
        auto lg = randn((size_t)T * NE, 2), bb = randn(NE, .086);
        bb[17] = -.91f;
        for (int e = 1; e < NE; e += 42)
            bb[e] = .5f;
        if (T > 1) {
            std::fill_n(lg.begin(), NE, 0.f);
            for (int e = 1; e < NE; e += 42)
                lg[NE + e] = 1.5f;
        }
        float *dlg = up(lg), *db = up(bb), *dwts = alloc<float>(T * MK);
        int *dids = alloc<int>(T * MK), *dng = alloc<int>(1), *dgs = alloc<int>(NE), *doff = alloc<int>(NE + 1), *drows = alloc<int>(T * MK);
        int *dpos = alloc<int>(T * MK), *dmiss = alloc<int>(1);
        m5n_route(dlg, db, scale, T, dids, dwts, dslot, dng, dgs, doff, drows, dpos, dmiss, 0);
        auto ids = down(dids, T * MK);
        auto wts = down(dwts, T * MK);

        long bad = 0, near = 0;
        Err ew;
        for (int t = 0; t < T; t++) {
            vector<double> p(NE), key(NE);
            for (int e = 0; e < NE; e++) {
                p[e] = sig(lg[(size_t)t * NE + e]);
                key[e] = p[e] + bb[e];
            }
            vector<int> o(NE);
            std::iota(o.begin(), o.end(), 0);
            std::stable_sort(o.begin(), o.end(), [&](int a, int c) { return key[a] > key[c]; });
            double sum = 0;
            for (int k = 0; k < MK; k++) {
                const int g = ids[t * MK + k];
                if (g != o[k])
                    (fabs(key[g] - key[o[k]]) < 1e-6 ? near : bad)++;
                sum += p[g];
            }
            for (int k = 0; k < MK; k++)
                ew.add(wts[t * MK + k], p[ids[t * MK + k]] / sum * scale);
        }

        // the plan from the experts picked
        const int n = T * MK;
        vector<int> cnt(NE), want_pos(n, -1), want_rows, want_gs, want_off;
        int miss = 0;
        for (int i = 0; i < n; i++)
            slot[ids[i]] >= 0 ? cnt[ids[i]]++ : miss++;
        for (int e = 0; e < NE; e++)
            if (cnt[e]) {
                want_gs.push_back(slot[e]);
                want_off.push_back((int)want_rows.size());
                for (int i = 0; i < n; i++)
                    if (ids[i] == e) {
                        want_pos[i] = (int)want_rows.size();
                        want_rows.push_back(i / MK);
                    }
            }
        want_off.push_back((int)want_rows.size());
        const int ng = down(dng, 1)[0], nmiss = down(dmiss, 1)[0];
        long pbad = (ng != (int)want_gs.size()) + (nmiss != miss);
        if (ng == (int)want_gs.size()) {
            auto gs = down(dgs, ng), off = down(doff, ng + 1);
            auto rows = down(drows, want_rows.size()), pos = down(dpos, n);
            for (int g = 0; g < ng; g++)
                pbad += (gs[g] != want_gs[g]) + (off[g] != want_off[g]);
            pbad += off[ng] != want_off[ng];
            for (size_t r = 0; r < want_rows.size(); r++)
                pbad += rows[r] != want_rows[r];
            for (int i = 0; i < n; i++)
                pbad += pos[i] != want_pos[i];
        }

        char name[96];
        snprintf(name, sizeof(name), "m5n_route T %d: experts", T);
        count(name, bad, n);
        if (near)
            printf("  %ld near ties picked otherwise\n", near);
        snprintf(name, sizeof(name), "m5n_route T %d: weights", T);
        result(name, ew, 1e-6);
        snprintf(name, sizeof(name), "m5n_route T %d: plan (%d groups, %d misses)", T, ng, nmiss);
        count(name, pbad, n);

        // gather and the latent norm (the CPU's part yr in mapped host memory)
        const int nr = (int)want_rows.size();
        auto yd = randn((size_t)std::max(nr, 1) * DL), w = randu(DL, .4, 2.3);
        float *dyd = up(yd), *dyg = alloc<float>((size_t)T * DL), *dw = up(w), *dout = alloc<float>((size_t)T * DL);
        m5n_moe_gather(dyd, dpos, dwts, dyg, T, 0);
        auto yg = down(dyg, (size_t)T * DL);
        Err eg;
        for (int t = 0; t < T; t++)
            for (int d = 0; d < DL; d++) {
                double s = 0;
                for (int k = 0; k < MK; k++)
                    if (want_pos[t * MK + k] >= 0)
                        s += (double)wts[t * MK + k] * yd[(size_t)want_pos[t * MK + k] * DL + d];
                eg.add(yg[(size_t)t * DL + d], s);
            }
        snprintf(name, sizeof(name), "m5n_moe_gather T %d", T);
        result(name, eg, 1e-6);

        float* yr;
        CK(cudaHostAlloc(&yr, (size_t)T * DL * 4, cudaHostAllocMapped));
        float* dyr;
        CK(cudaHostGetDevicePointer(&dyr, yr, 0));
        int* dn = alloc<int>(1);
        for (int c = 0; c < 3; c++) {   // yg + yr; yg alone (yr not read: NaN); yr alone
            const int nm = c == 1 ? 0 : 3;
            CK(cudaMemcpy(dn, &nm, 4, cudaMemcpyHostToDevice));
            auto r = randn((size_t)T * DL, .5);
            for (size_t i = 0; i < r.size(); i++)
                yr[i] = c == 1 ? NAN : r[i];
            m5n_latent_norm(c == 2 ? nullptr : dyg, dyr, dn, dw, eps, dout, T, 0);
            auto out = down(dout, (size_t)T * DL);
            Err el;
            for (int t = 0; t < T; t++) {
                vector<double> x(DL);
                double ss = 0;
                for (int d = 0; d < DL; d++) {
                    x[d] = (c == 2 ? 0. : yg[(size_t)t * DL + d]) + (c == 1 ? 0. : r[(size_t)t * DL + d]);
                    ss += x[d] * x[d];
                }
                const double rs = 1 / sqrt(ss / DL + eps);
                for (int d = 0; d < DL; d++)
                    el.add(out[(size_t)t * DL + d], x[d] * rs * w[d]);
            }
            const char* what[3] = { "yg + yr", "yg", "yr" };
            snprintf(name, sizeof(name), "m5n_latent_norm T %d (%s)", T, what[c]);
            result(name, el, 1e-5);
        }
        CK(cudaFreeHost(yr));
    }

    const size_t n = 100003;
    auto x = randn(n, 20);
    float *dx = up(x), *dh = alloc<float>(n);
    for (int inplace = 0; inplace < 2; inplace++) {
        m5n_relu2(dx, inplace ? dx : dh, n, 16.f, 0);
        auto h = down(inplace ? dx : dh, n);
        Err e;
        for (size_t i = 0; i < n; i++) {
            const double r = std::max(0., 16 * tanh(x[i] / 16.));
            e.add(h[i], r * r);
        }
        result(inplace ? "m5n_relu2 (in place)" : "m5n_relu2", e, 1e-6);
    }
}

int main() {
    residual();
    gate_norm();
    layernorm();
    gdp();
    attention();
    ffn();
    CK(cudaDeviceSynchronize());
    printf("failures: %d\n", failures);
    return failures != 0;
}
