#pragma once
// CPU GEMM through the fbop kernels: activations quantized to Q8_K (256-element weight blocks) or Q8_0, the highest
// allowed ISA this CPU runs, with optional row-count dispatch, f32 out. One call runs on the calling thread.
#include "../src/std.h"
#include "../src/common.h"
#include "../src/cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace cpug {

struct Registry {
    vector<fb::Kernel> all;                                  // every kernel this CPU runs
    const fb::Kernel* best[fb::T_COUNT][fb::T_COUNT] = {};   // [weights][activations]: the int8 kernel of the best ISA
    const fb::Kernel* avx2[fb::T_COUNT][fb::T_COUNT] = {};
    bool rows = false;
    int unit = 16;   // rows a GEMM's N must be a multiple of: the widest register tile (AVX-512's packed paths: 32)

    void init() {
        const fb::CpuInfo ci = fb::detect_cpu();
        if (const char* policy = getenv("FB_CPU_DISPATCH")) {
            if (strcmp(policy, "highest") && strcmp(policy, "rows")) {
                fprintf(stderr, "unknown FB_CPU_DISPATCH: %s\n", policy);
                exit(1);
            }

            rows = !strcmp(policy, "rows");
        }

        int max_isa = fb::ISA_COUNT - 1;
        if (const char* cap = getenv("FB_CPU_ISA")) {
            max_isa = -1;
            for (int i = 0; i < fb::ISA_COUNT; ++i)
                if (!strcmp(cap, fb::kIsaNames[i]))
                    max_isa = i;
            if (max_isa < 0) {
                fprintf(stderr, "unknown FB_CPU_ISA: %s\n", cap);
                exit(1);
            }
        }

        all.resize(4096);
        int n = 0;
        const pair<int (*)(fb::Kernel*), uint32_t> regs[] = {
            // each ISA's kernels, and the CPU features they need
            { fb::reg_scalar, 0 },
            { fb::reg_sse42, fb::F_SSE42 },
            { fb::reg_avx2, fb::F_AVX2 },
            { fb::reg_avxvnni, fb::F_AVXVNNI },
            { fb::reg_avx512, fb::F_AVX512 },
            { fb::reg_avx512vnni, fb::F_AVX512VNNI },
            { fb::reg_amx, fb::F_AVX512 | fb::F_AMX },
        };

        for (auto [reg, need] : regs)
            if ((need & ~ci.feats) == 0)
                n += reg(all.data() + n);
        all.resize(n);
        for (auto& k : all) {
            const bool ok_path = !strcmp(k.path, "i8") || (!strcmp(k.path, "f32") && k.w == fb::T_F16 && k.a == fb::T_F32);
            if ((k.need & ~ci.feats) || k.isa > max_isa || !ok_path)
                continue;

            const fb::Kernel*& b = best[k.w][k.a];
            if (!b || k.isa > b->isa)
                b = &k;
            if (k.isa >= fb::ISA_AVX512)
                unit = 32;
            if (k.isa == fb::ISA_AVX2)
                avx2[k.w][k.a] = &k;
        }

        printf("cpu: %s, %d kernels\n", ci.brand.c_str(), n);
        if (getenv("FB_CPU_ISA"))
            printf("cpu: ISA ceiling %s\n", fb::kIsaNames[max_isa]);
        if (rows)
            printf("cpu: row-count dispatch for QFN expert shapes\n");
    }

    const fb::Kernel* pick(int wt, int at, int M, int K) const {
        const auto* k = best[wt][at];
        if (!rows || !k || k->isa != fb::ISA_AVX512VNNI || !avx2[wt][at])
            return k;

        const bool gu =
            K == 2560 && at == fb::T_Q8_K && (wt == fb::T_IQ2_S || wt == fb::T_IQ3_XXS || wt == fb::T_IQ3_S || wt == fb::T_IQ4_XS);
        const bool down = K == 640 && at == fb::T_Q8_0 && (wt == fb::T_IQ4_NL || wt == fb::T_Q2_0);
        return (gu && M <= 4) || (down && M <= 2) ? avx2[wt][at] : k;
    }
};
inline Registry g_reg;

// bytes of a row of n values in format t
inline size_t row_bytes(int t, int n) {
    return (size_t)(n / fb::kTypes[t].block) * fb::kTypes[t].bytes;
}

// the activation format for weights of format wt over K
inline int act_type(int wt, int K) {
    return fb::kTypes[wt].block == 256 && K % 256 == 0 ? fb::T_Q8_K : fb::T_Q8_0;
}

// X (M x K f32) quantized for weights of format wt into a, a row each lda bytes; q(t, x, dst, K) fills one row
template <class Q> size_t quantize(int wt, const float* X, int M, int K, vector<uint8_t>& a, Q q) {
    const int at = act_type(wt, K);
    const size_t lda = row_bytes(at, K);
    a.resize(lda * M + 64);
    for (int m = 0; m < M; m++)
        q(at, X + (size_t)m * K, a.data() + m * lda, K);
    return lda;
}

// Y[m][n] = A[m] . W[n] for n < N (a multiple of g_reg.unit), A the M rows quantize made
inline void run(int wt, const uint8_t* W, size_t ldw, const uint8_t* A, size_t lda, int M, int K, float* Y, int N) {
    const int at = act_type(wt, K);
    const fb::Kernel* k = g_reg.pick(wt, at, M, K);
    if (!k) {
        fprintf(stderr, "no CPU kernel for %s x %s\n", fb::kTypes[wt].name, fb::kTypes[at].name);
        exit(1);
    }

    fb::GemmArgs g{};
    g.M = M;
    g.N = N;
    g.K = K;
    g.A = A;
    g.lda = lda;
    g.W = W;
    g.ldw = ldw;
    g.C = (uint8_t*)Y;
    g.ldc = (size_t)N * 4;
    g.out = fb::T_F32;
    g.nb = N % 64 == 0 ? 64 : N % 32 == 0 ? 32 : 16;
    g.n0 = 0;   // every column and row, on this thread
    g.n1 = N;
    g.m0 = 0;
    g.m1 = M;
    k->fn(g);
}

// Y[m][n] = X[m] . W[n] for f16 weights W (N x K) and f32 activations X (M x K)
inline void run_f16(const uint8_t* W, size_t ldw, const float* X, int M, int K, float* Y, int N) {
    const fb::Kernel* k = g_reg.pick(fb::T_F16, fb::T_F32, M, K);
    if (!k) {
        fprintf(stderr, "no CPU kernel for f16 x f32\n");
        exit(1);
    }

    fb::GemmArgs g{};
    g.M = M;
    g.N = N;
    g.K = K;
    g.A = (const uint8_t*)X;
    g.lda = (size_t)K * 4;
    g.W = W;
    g.ldw = ldw;
    g.C = (uint8_t*)Y;
    g.ldc = (size_t)N * 4;
    g.out = fb::T_F32;
    g.nb = N % 64 == 0 ? 64 : N % 32 == 0 ? 32 : 16;
    g.n0 = 0;
    g.n1 = N;
    g.m0 = 0;
    g.m1 = M;
    k->fn(g);
}

// Y[m][n] = X[m] . W[n] for n < N; X is M x K f32
template <class Q>
void gemm(int wt, const uint8_t* W, size_t ldw, const float* X, int M, int K, float* Y, int N, vector<uint8_t>& scratch, Q quantize) {
    const size_t lda = cpug::quantize(wt, X, M, K, scratch, quantize);
    run(wt, W, ldw, scratch.data(), lda, M, K, Y, N);
}

}   // namespace cpug
