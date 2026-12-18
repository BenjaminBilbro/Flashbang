#pragma once
#include "formats/all.h"

namespace FB_NS {

template <class T> FB_INLINE void quant(const float* x, uint8_t* dst, int n) {
#if FB_ISA >= FB_AVX2
    T::quant256(x, dst, n);
#else
    T::quant_ref(x, dst, n);
#endif
}

// fused output conversion of one row segment
inline void store_row(Type t, const float* x, int n, uint8_t* dst) {
    switch (t) {
        case T_F32:
            memcpy(dst, x, 4 * (size_t)n);
            break;
        case T_F16:
            quant<F16>(x, dst, n);
            break;
        case T_BF16:
            quant<BF16>(x, dst, n);
            break;
        case T_Q8_0:
            quant<Q8_0>(x, dst, n);
            break;
        case T_Q8_1:
            quant<Q8_1>(x, dst, n);
            break;
        case T_Q8_K:
            quant<Q8_K>(x, dst, n);
            break;
        default:
            break;
    }
}

inline constexpr int kPF = 512;   // software prefetch distance of the direct paths (mk_i8b, mk_i8c), bytes

// pre-decoded int8 weights of one CK chunk (packed path): quants, per-lane scales (and offsets)
template <bool MIN> struct RecI8 {
    vi8 q;
    vf s;
};

template <> struct RecI8<true> {
    vi8 q;
    vf s, m;
};

// Micro-kernels add their RM x RN tile over [k0, k1) into out[i * ldo + j].

// int8 path: per CK chunk, W decodes to q (int8) with per-lane scale s and offset m, A to int8 with scale.
// w.a = s*sa*dot(q, a) + m*sa*sum(a), lane-wise. PK: w[j] are RecI8 records starting at k0, else raw rows.
template <class W, class A, int RM, int RN, bool PK>
FB_NOINLINE void mk_i8(const uint8_t* const* a, const uint8_t* const* w, int k0, int k1, float* out, int ldo) {
    using R = RecI8<W::kMin>;
    vf acc[RM][RN];
    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            acc[i][j] = vzero();
    for (int k = k0; k < k1; k += CK) {
        vi8 av[RM];
        vf as[RM], am[RM], unused;
        for (int i = 0; i < RM; i++) {
            dec<A>(a[i], k, av[i], as[i], unused);
            if constexpr (W::kMin)
                am[i] = mul(cvt(sum4(av[i])), as[i]);
        }

        for (int j = 0; j < RN; j++) {
            vi8 q;
            vf s, m;
            if constexpr (PK) {
                const R& r = ((const R*)w[j])[(k - k0) / CK];
                q = r.q;
                s = r.s;
                if constexpr (W::kMin)
                    m = r.m;
            } else {
                dec<W>(w[j], k, q, s, m);
            }

            if constexpr (W::kSigned) {
                vi8 qa = abs8(q);
                for (int i = 0; i < RM; i++)
                    acc[i][j] = fmadd(cvt(dot_us(qa, sign8(av[i], q))), mul(s, as[i]), acc[i][j]);
            } else {
                for (int i = 0; i < RM; i++)
                    acc[i][j] = fmadd(cvt(dot_us(q, av[i])), mul(s, as[i]), acc[i][j]);
            }

            if constexpr (W::kMin)
                for (int i = 0; i < RM; i++)
                    acc[i][j] = fmadd(m, am[i], acc[i][j]);
        }
    }

    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            out[i * ldo + j] += hsum(acc[i][j]);
}

// fp32 path, decode on the fly: both sides decode to fp32, FMA
template <class W, class A, int RM, int RN>
FB_NOINLINE void mk_f32(const uint8_t* const* a, const uint8_t* const* w, int k0, int k1, float* out, int ldo) {
    vf32 acc[RM][RN];
    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            acc[i][j] = zero32();
    for (int k = k0; k < k1; k += 32) {
        fch av[RM];
        for (int i = 0; i < RM; i++)
            decf<A>(a[i], k, av[i]);
        for (int j = 0; j < RN; j++) {
            fch wv;
            decf<W>(w[j], k, wv);
            for (int i = 0; i < RM; i++)
                for (int v = 0; v < NV; v++)
                    acc[i][j] = fma32(wv.v[v], av[i].v[v], acc[i][j]);
        }
    }

    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            out[i * ldo + j] += hsum32(acc[i][j]);
}

// fp32 path, packed, outer products: a[i] are fp32 rows for [k0, k1), w[0] the RN weight columns
// transposed to [k][RN]. Accumulators hold the RM x RN output tile directly (no horizontal sums).
template <int RM, int RN> FB_NOINLINE void mk_f32p(const uint8_t* const* a, const uint8_t* const* w, int k0, int k1, float* out, int ldo) {
    constexpr int NJ = RN / VW;
    vf32 acc[RM][NJ];
    for (int i = 0; i < RM; i++)
        for (int j = 0; j < NJ; j++)
            acc[i][j] = ld32(out + i * ldo + VW * j);
    const float* ap[RM];
    for (int i = 0; i < RM; i++)
        ap[i] = (const float*)a[i];
    const float* wp = (const float*)w[0];
    for (int k = 0; k < k1 - k0; k++, wp += RN) {
        vf32 wv[NJ];
        for (int j = 0; j < NJ; j++)
            wv[j] = ld32(wp + VW * j);
        for (int i = 0; i < RM; i++) {
            vf32 av = bc32(ap[i][k]);
            for (int j = 0; j < NJ; j++)
                acc[i][j] = fma32(av, wv[j], acc[i][j]);
        }
    }

    for (int i = 0; i < RM; i++)
        for (int j = 0; j < NJ; j++)
            st32(out + i * ldo + VW * j, acc[i][j]);
}

#if FB_ISA >= FB_AVX512VNNI
// bf16 dot path (AVX512_BF16): W decodes to fp32 then rounds to bf16, A is bf16
template <class W, int RM, int RN>
FB_NOINLINE void mk_bf16(const uint8_t* const* a, const uint8_t* const* w, int k0, int k1, float* out, int ldo) {
    __m512 acc[RM][RN];
    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            acc[i][j] = _mm512_setzero_ps();
    for (int k = k0; k < k1; k += 32) {
        __m512bh av[RM];
        for (int i = 0; i < RM; i++)
            av[i] = (__m512bh)_mm512_loadu_si512(a[i] + 2 * (size_t)k);
        for (int j = 0; j < RN; j++) {
            fch wv;
            decf<W>(w[j], k, wv);
            __m512bh wb = _mm512_cvtne2ps_pbh(wv.v[1], wv.v[0]);
            for (int i = 0; i < RM; i++)
                acc[i][j] = _mm512_dpbf16_ps(acc[i][j], av[i], wb);
        }
    }

    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            out[i * ldo + j] += _mm512_reduce_add_ps(acc[i][j]);
}
#endif

// Decode on the fly, for few rows (GEMV-like, weight streaming bound):
// N panels of nb columns, RM x RN register tiles over the full K
template <int RM, int RN, auto MK> void drive_direct(const GemmArgs& g) {
    alignas(64) float pan[RM][256];
    for (int n0 = g.n0; n0 < g.n1; n0 += g.nb) {
        for (int m0 = g.m0; m0 < g.m1; m0 += RM) {
            const uint8_t* ap[RM];
            for (int i = 0; i < RM; i++)
                ap[i] = g.A + (size_t)imin(m0 + i, g.m1 - 1) * g.lda;
            memset(pan, 0, sizeof(pan));
            for (int j = 0; j < g.nb; j += RN) {
                const uint8_t* wp[RN];
                for (int jj = 0; jj < RN; jj++)
                    wp[jj] = g.W + (size_t)(n0 + j + jj) * g.ldw;
                MK(ap, wp, 0, g.K, &pan[0][j], 256);
            }

            for (int i = 0; i < RM && m0 + i < g.m1; i++)
                store_row(g.out, pan[i], g.nb, g.C + (size_t)(m0 + i) * g.ldc + row_bytes(g.out, n0));
        }
    }
}

// Blocked (BLIS-like): per panel of up to NB columns (a multiple of nb), block of mc rows and K block of kc,
// RN weight rows are decoded once into an L1-sized buffer and reused by every RM-row tile of the block (the
// A block, packed once per panel, stays in L2). Partial sums over K blocks accumulate in acc, converted to
// the output format once per panel.
// A path P: RM x RN register tile, its default K block KC and row block MC, kWB packed weight bytes per element and
// RN columns, kAB (A rows are packed into a buffer, else used in place), the micro-kernel mk, pack_a (one A row's
// [k0, k1), returns where it is) and pack_w (RN weight columns' [k0, k1) into the buffer, their addresses into wp).
template <class P> void drive_packed(const GemmArgs& g) {
    constexpr int RM = P::RM, RN = P::RN;
    const int kc = imin(g.kc ? g.kc : P::KC, g.K), mc = imin(g.mc ? g.mc : P::MC, g.m1 - g.m0);

    // acc has RM spare rows: tail tiles compute duplicate rows into them, never stored
    const int NB = imax(g.nb, 512 / g.nb * g.nb);
    const size_t accn = (size_t)(mc + RM) * NB;
    Buf wb((size_t)RN * kc * P::kWB), ab(P::kAB ? (size_t)mc * kc * 4 : 0), accb(accn * 4), arb(sizeof(void*) * mc);
    float* acc = accb.as<float>();
    const uint8_t** ar = arb.as<const uint8_t*>();
    for (int n0 = g.n0; n0 < g.n1; n0 += NB) {
        const int nb = imin(NB, g.n1 - n0);
        for (int mb = g.m0; mb < g.m1; mb += mc) {
            const int me = imin(mb + mc, g.m1);
            memset(acc, 0, accn * 4);
            for (int k0 = 0; k0 < g.K; k0 += kc) {
                const int k1 = imin(k0 + kc, g.K);
                for (int i = mb; i < me; i++)
                    ar[i - mb] = P::pack_a(g.A + (size_t)i * g.lda, k0, k1, ab.as<uint8_t>() + (size_t)(i - mb) * kc * 4);
                for (int j = 0; j < nb; j += RN) {
                    const uint8_t* wp[RN];
                    P::pack_w(g, n0 + j, k0, k1, wb.as<uint8_t>(), wp);
                    for (int m0 = mb; m0 < me; m0 += RM) {
                        const uint8_t* ap[RM];
                        for (int i = 0; i < RM; i++)
                            ap[i] = ar[imin(m0 + i, me - 1) - mb];
                        P::mk(ap, wp, k0, k1, acc + (size_t)(m0 - mb) * NB + j, NB);
                    }
                }
            }

            for (int i = mb; i < me; i++)
                store_row(g.out, acc + (size_t)(i - mb) * NB, nb, g.C + (size_t)i * g.ldc + row_bytes(g.out, n0));
        }
    }
}

// register tiles: I int8 dot, F fp32 dot (direct path), O fp32 outer product (packed path, 2 vectors wide)
#if FB_ISA <= FB_SSE42
inline constexpr int RMI = 2, RNI = 2, RMF = 2, RNF = 2, RMO = 4;
#elif FB_ISA <= FB_AVXVNNI
inline constexpr int RMI = 2, RNI = 4, RMF = 2, RNF = 4, RMO = 6;
#else
inline constexpr int RMI = 4, RNI = 4, RMF = 4, RNF = 4, RMO = 8;
#endif
inline constexpr int RNO = 2 * VW;

// packed int8 path: A rows used in place, W decoded to RecI8 records (even for Q8_0 this beats
// re-decoding raw rows on AVX2)
template <class W, class A> struct PathI8 {
    using R = RecI8<W::kMin>;
    static constexpr int RM = RMI, RN = RNI, KC = 2048, MC = 128, kWB = sizeof(R) / CK;
    static constexpr bool kAB = false;
    static constexpr auto mk = &mk_i8<W, A, RM, RN, true>;
    static FB_INLINE const uint8_t* pack_a(const uint8_t* row, int, int, uint8_t*) { return row; }

    // columns [n, n + RN) -> one record run per column
    static FB_INLINE void pack_w(const GemmArgs& g, int n, int k0, int k1, uint8_t* buf, const uint8_t** wp) {
        for (int jj = 0; jj < RN; jj++) {
            const uint8_t* row = g.W + (size_t)(n + jj) * g.ldw;
            R* r = (R*)(buf + (size_t)jj * (k1 - k0) * kWB);
            wp[jj] = (const uint8_t*)r;
            vf unused;
            for (int k = k0; k < k1; k += CK, r++) {
                if constexpr (W::kMin)
                    dec<W>(row, k, r->q, r->s, r->m);
                else
                    dec<W>(row, k, r->q, r->s, unused);
            }
        }
    }
};

#if FB_ISA == FB_SSE42
// SSE packed int8 path, outer products. On Westmere pmaddubsw, pmaddwd, cvtdq2ps and addps share one
// port, so the dot form's float scaling per (row, column) chunk costs as much as the int8 dots. Here a
// vector holds 4 columns x 4 k, int32 sums run over a scale group G, then one float step per group.
// The decoders' max |q| picks the scheme: <= 64 biases A to unsigned (a + 128, removed by a per column
// correction), larger uses |q| x sign(a, q). With the bias, T steps of pmaddubsw add up in int16 before
// one pmaddwd while T * 2 * 255 * |q| fits int16.
constexpr int qmax(Type t) {
    switch (t) {
        case T_Q1_0:
        case T_TQ1_0:
            return 1;
        case T_Q2_0:
        case T_TQ2_0:
            return 2;
        case T_Q2_K:
            return 3;
        case T_Q3_K:
            return 4;
        case T_Q4_0:
            return 8;
        case T_IQ1_S:
        case T_IQ1_M:
            return 9;
        case T_MXFP4:
        case T_NVFP4:
            return 12;
        case T_Q4_1:
        case T_Q4_K:
        case T_IQ3_S:
            return 15;
        case T_Q5_0:
            return 16;
        case T_Q5_1:
        case T_Q5_K:
            return 31;
        case T_Q6_K:
            return 32;
        case T_IQ2_XXS:
        case T_IQ2_XS:
        case T_IQ2_S:
            return 43;
        case T_IQ3_XXS:
            return 62;
        default:
            return 128;   // q8_0, iq4_nl, iq4_xs
    }
}
template <class W> inline constexpr int kQmax = qmax(W::id);
template <int L> FB_INLINE __m128i lane4(__m128i x) {
    return _mm_shuffle_epi32(x, L * 0x55);
}

FB_INLINE int hsum_i32(__m128i x) {
    x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4e));
    return _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32(x, 0xb1)));
}

// a[i]: packed A rows, w[0]: packed W micro-panel (layout in PathI8O)
template <class W, int RM, int NJ>
FB_NOINLINE void mk_i8o(const uint8_t* const* a, const uint8_t* const* w, int k0, int k1, float* out, int ldo) {
    constexpr int G = W::G, S = G / 4, T = kQmax<W> <= 16 ? 4 : kQmax<W> <= 32 ? 2 : 1;
    constexpr bool big = kQmax < W >> 64;
    const int ng = (k1 - k0) / G;
    const __m128i one = _mm_set1_epi16(1);
    __m128 acc[RM][NJ];
    for (int i = 0; i < RM; i++)
        for (int j = 0; j < NJ; j++)
            acc[i][j] = _mm_loadu_ps(out + i * ldo + 4 * j);
    const __m128i* wp = (const __m128i*)w[0];
    for (int gi = 0; gi < ng; gi++) {
        __m128i ia[RM][NJ];
        for (int j = 0; j < NJ; j++) {
            const __m128i c = big ? _mm_setzero_si128() : _mm_load_si128(wp + j);
            for (int i = 0; i < RM; i++)
                ia[i][j] = c;
        }

        if constexpr (!big)
            wp += NJ;
        for (int t = 0; t < S; t += 4) {
            __m128i a4[RM];
            for (int i = 0; i < RM; i++)
                a4[i] = _mm_load_si128((const __m128i*)(a[i] + gi * G + 4 * t));
            // steps L .. L + T - 1; pshufd broadcasts 4 k of A and is the copy pmaddubsw overwrites
            auto step = [&]<int L>() {
                for (int j = 0; j < NJ; j++) {
                    __m128i wq[T];
                    for (int u = 0; u < T; u++)
                        wq[u] = _mm_load_si128(wp + u * NJ + j);
                    for (int i = 0; i < RM; i++) {
                        __m128i p;
                        if constexpr (big) {
                            p = _mm_maddubs_epi16(_mm_abs_epi8(wq[0]), _mm_sign_epi8(lane4<L>(a4[i]), wq[0]));
                        } else {
                            p = _mm_maddubs_epi16(lane4<L>(a4[i]), wq[0]);
                            if constexpr (T >= 2)
                                p = _mm_add_epi16(p, _mm_maddubs_epi16(lane4<L + 1>(a4[i]), wq[1]));
                            if constexpr (T == 4) {
                                p = _mm_add_epi16(p, _mm_maddubs_epi16(lane4<L + 2>(a4[i]), wq[2]));
                                p = _mm_add_epi16(p, _mm_maddubs_epi16(lane4<L + 3>(a4[i]), wq[3]));
                            }
                        }

                        ia[i][j] = _mm_add_epi32(ia[i][j], _mm_madd_epi16(p, one));
                    }
                }

                wp += T * NJ;
            };

            step.template operator()<0>();
            if constexpr (T == 1)
                step.template operator()<1>();
            if constexpr (T <= 2)
                step.template operator()<2>();
            if constexpr (T == 1)
                step.template operator()<3>();
        }

        for (int j = 0; j < NJ; j++) {
            const __m128 ws = _mm_castsi128_ps(_mm_load_si128(wp + j));
            for (int i = 0; i < RM; i++) {
                const float* sa = (const float*)(a[i] + (k1 - k0));
                acc[i][j] = _mm_add_ps(acc[i][j], _mm_mul_ps(_mm_cvtepi32_ps(ia[i][j]), _mm_mul_ps(ws, _mm_set1_ps(sa[gi]))));
                if constexpr (W::kMin)
                    acc[i][j] = _mm_add_ps(acc[i][j], _mm_mul_ps(_mm_castsi128_ps(_mm_load_si128(wp + NJ + j)), _mm_set1_ps(sa[ng + gi])));
            }
        }

        wp += W::kMin ? 2 * NJ : NJ;
    }

    for (int i = 0; i < RM; i++)
        for (int j = 0; j < NJ; j++)
            _mm_storeu_ps(out + i * ldo + 4 * j, acc[i][j]);
}

template <class W, class A> struct PathI8O {
    static constexpr int RM = 2, NJ = 2, RN = 4 * NJ, G = W::G, S = G / 4, KC = 1024, MC = 128, kWB = 2;
    static constexpr bool kAB = true, kBig = kQmax<W> > 64;
    static constexpr auto mk = &mk_i8o<W, RM, NJ>;

    // A row: k1 - k0 int8 (biased unless kBig), then per group float scale, [scale * sum(a) for mins]
    static FB_INLINE const uint8_t* pack_a(const uint8_t* row, int k0, int k1, uint8_t* dst) {
        float* sa = (float*)(dst + (k1 - k0));
        for (int k = k0; k < k1; k += 32) {
            vi8 q;
            vf s, unused;
            dec<A>(row, k, q, s, unused);
            for (int h = 0; h < 2; h++)
                _mm_store_si128((__m128i*)(dst + (k - k0) + 16 * h), kBig ? q.v[h] : _mm_xor_si128(q.v[h], _mm_set1_epi8(-128)));
            const vi32 s4 = sum4(q);
            for (int h = 0; h < 32 / G; h++) {
                const int gi = (k - k0) / G + h;
                sa[gi] = _mm_cvtss_f32(s.v[0]);
                if constexpr (W::kMin)
                    sa[(k1 - k0) / G + gi] = sa[gi] * (float)hsum_i32(G == 32 ? _mm_add_epi32(s4.v[0], s4.v[1]) : s4.v[h]);
            }
        }

        return dst;
    }

    // per group, 16-byte vectors of 4 columns: [bias correction] x NJ, (4 k of q) x S x NJ, s x NJ, [m x NJ]
    static FB_INLINE __m128 lane0x4(const vf* x, int h) {   // lane 0 of x[c].v[h], c = 0..3
        return _mm_movelh_ps(_mm_unpacklo_ps(x[0].v[h], x[1].v[h]), _mm_unpacklo_ps(x[2].v[h], x[3].v[h]));
    }

    static FB_INLINE void pack_w(const GemmArgs& g, int n, int k0, int k1, uint8_t* buf, const uint8_t** wp) {
        __m128i* o = (__m128i*)buf;
        wp[0] = buf;
        for (int k = k0; k < k1; k += 32) {
            __m128i tq[8][NJ];           // step t: k 4t..4t+3 of 4 columns
            __m128 s[2][NJ], m[2][NJ];   // per 16 k (scales are constant over G >= 16)
            for (int jv = 0; jv < NJ; jv++) {
                vi8 q[4];
                vf sv[4], mv[4];
                for (int c = 0; c < 4; c++)
                    dec<W>(g.W + (size_t)(n + 4 * jv + c) * g.ldw, k, q[c], sv[c], mv[c]);
                for (int h = 0; h < 2; h++) {
                    const __m128i t0 = _mm_unpacklo_epi32(q[0].v[h], q[1].v[h]), t1 = _mm_unpacklo_epi32(q[2].v[h], q[3].v[h]);
                    const __m128i t2 = _mm_unpackhi_epi32(q[0].v[h], q[1].v[h]), t3 = _mm_unpackhi_epi32(q[2].v[h], q[3].v[h]);
                    tq[4 * h][jv] = _mm_unpacklo_epi64(t0, t1);
                    tq[4 * h + 1][jv] = _mm_unpackhi_epi64(t0, t1);
                    tq[4 * h + 2][jv] = _mm_unpacklo_epi64(t2, t3);
                    tq[4 * h + 3][jv] = _mm_unpackhi_epi64(t2, t3);
                    s[h][jv] = lane0x4(sv, h);
                    if constexpr (W::kMin)
                        m[h][jv] = lane0x4(mv, h);
                }
            }

            for (int t0 = 0; t0 < 8; t0 += S) {
                if constexpr (!kBig)
                    for (int jv = 0; jv < NJ; jv++) {   // -128 * sum of each column's q over the group
                        __m128i c = _mm_setzero_si128();
                        for (int t = t0; t < t0 + S; t++)
                            c = _mm_add_epi32(c, _mm_madd_epi16(_mm_maddubs_epi16(_mm_set1_epi8(1), tq[t][jv]), _mm_set1_epi16(1)));
                        *o++ = _mm_sub_epi32(_mm_setzero_si128(), _mm_slli_epi32(c, 7));
                    }
                for (int t = t0; t < t0 + S; t++)
                    for (int jv = 0; jv < NJ; jv++)
                        *o++ = tq[t][jv];
                for (int jv = 0; jv < NJ; jv++)
                    *o++ = _mm_castps_si128(s[t0 / 4][jv]);
                if constexpr (W::kMin)
                    for (int jv = 0; jv < NJ; jv++)
                        *o++ = _mm_castps_si128(m[t0 / 4][jv]);
            }
        }
    }
};

// SSE direct paths (few rows). mk_i8b: formats whose sub-block scales are small integers times one float per 256
// (dec128u: |q|, +-1 signs, int16 scales) against Q8_K. pmaddwd applies the integer scales, so the int32 sums run
// over the whole block and the float step is once per 256 instead of per 32. |sum| < 16 * 4 * 127 * 127 * 32.
template <class W, int RM, int RN>
FB_NOINLINE void mk_i8b(const uint8_t* const* a, const uint8_t* const* w, int k0, int k1, float* out, int ldo) {
    __m128 acc[RM][RN];
    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            acc[i][j] = _mm_setzero_ps();
    for (int k = k0; k < k1; k += 256) {
        const blk_q8_K* ab[RM];
        for (int i = 0; i < RM; i++)
            ab[i] = (const blk_q8_K*)a[i] + k / 256;
        __m128i ia[RM][RN];
        for (int i = 0; i < RM; i++)
            for (int j = 0; j < RN; j++)
                ia[i][j] = _mm_setzero_si128();
        const typename W::B* wb[RN];
        for (int j = 0; j < RN; j++) {   // the weight rows (contiguous) ahead: their loads stall otherwise
            wb[j] = &W::blk(w[j], k);
            for (int o = 0; o < (int)sizeof(typename W::B); o += 64)
                _mm_prefetch((const char*)wb[j] + kPF + o, _MM_HINT_T0);
        }
#ifdef __GNUC__
#pragma GCC unroll 8
#endif
        for (int c = 0; c < 8; c++) {   // unrolled: the decoders' offsets are constants
            __m128i av[RM][2];
            for (int i = 0; i < RM; i++)
                for (int h = 0; h < 2; h++)
                    av[i][h] = _mm_loadu_si128((const __m128i*)(ab[i]->qs + 32 * c + 16 * h));
            for (int j = 0; j < RN; j++) {
                __m128i u[2], g[2], sc[2];
                W::dec128u(*wb[j], c, u, g, sc);
                for (int i = 0; i < RM; i++)
                    for (int h = 0; h < 2; h++)
                        ia[i][j] = _mm_add_epi32(ia[i][j], _mm_madd_epi16(_mm_maddubs_epi16(u[h], _mm_sign_epi8(av[i][h], g[h])), sc[h]));
            }
        }

        for (int j = 0; j < RN; j++) {
            const float dw = W::dsb(*wb[j]);
            for (int i = 0; i < RM; i++)
                acc[i][j] = _mm_add_ps(acc[i][j], _mm_mul_ps(_mm_cvtepi32_ps(ia[i][j]), _mm_set1_ps(dw * ab[i]->d)));
        }
    }

    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            out[i * ldo + j] += hsum128(acc[i][j]);
}

// mk_i8c: signed formats with one scale per 32 or more against Q8_0 (one per 32): both halves' int32 sums add up
// before the one float step per 32 (in int16 first when the pmaddubsw sums leave room), the scale product a scalar.
// Formats of small unsigned codes (dec128c, x = d * (code - kOff)) skip the sign handling: pmaddubsw(code, a), less
// kOff * sum(a), which each A chunk computes once for all the columns.
template <class W, int RM, int RN>
FB_NOINLINE void mk_i8c(const uint8_t* const* a, const uint8_t* const* w, int k0, int k1, float* out, int ldo) {
    constexpr bool w16 = 4 * kQmax<W> * 128 <= 32767, uc = requires { &W::dec128c; };
    const __m128i one = _mm_set1_epi16(1);
    __m128 acc[RM][RN];
    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            acc[i][j] = _mm_setzero_ps();
    for (int k = k0; k < k1; k += 32) {
        __m128i av[RM][2], sa[RM];
        float da[RM];
        for (int i = 0; i < RM; i++) {
            const blk_q8_0& b = ((const blk_q8_0*)a[i])[k / 32];
            av[i][0] = _mm_loadu_si128((const __m128i*)b.qs);
            av[i][1] = _mm_loadu_si128((const __m128i*)(b.qs + 16));
            da[i] = f16(b.d);
            if constexpr (uc) {
                const __m128i o8 = _mm_set1_epi8(1);
                sa[i] = _mm_madd_epi16(_mm_add_epi16(_mm_maddubs_epi16(o8, av[i][0]), _mm_maddubs_epi16(o8, av[i][1])), one);
                if constexpr (uc && W::kOff != 1)
                    sa[i] = _mm_mullo_epi32(sa[i], _mm_set1_epi32(W::kOff));
            }
        }

        for (int j = 0; j < RN; j++) {
            _mm_prefetch((const char*)w[j] + row_bytes(W::id, k) + kPF, _MM_HINT_T0);
            if constexpr (uc) {
                __m128i cq[2];
                float dw;
                W::dec128c(w[j], k, cq, dw);
                for (int i = 0; i < RM; i++) {
                    const __m128i p = _mm_add_epi16(_mm_maddubs_epi16(cq[0], av[i][0]), _mm_maddubs_epi16(cq[1], av[i][1]));
                    const __m128i t = _mm_sub_epi32(_mm_madd_epi16(p, one), sa[i]);
                    acc[i][j] = _mm_add_ps(acc[i][j], _mm_mul_ps(_mm_cvtepi32_ps(t), _mm_set1_ps(dw * da[i])));
                }

                continue;
            }

            __m128i q[2];
            __m128 s[2], m[2];
            W::dec128(w[j], k, q, s, m);
            const __m128i u0 = _mm_abs_epi8(q[0]), u1 = _mm_abs_epi8(q[1]);
            const float dw = _mm_cvtss_f32(s[0]);
            for (int i = 0; i < RM; i++) {
                const __m128i p0 = _mm_maddubs_epi16(u0, _mm_sign_epi8(av[i][0], q[0])),
                              p1 = _mm_maddubs_epi16(u1, _mm_sign_epi8(av[i][1], q[1]));
                const __m128i t =
                    w16 ? _mm_madd_epi16(_mm_add_epi16(p0, p1), one) : _mm_add_epi32(_mm_madd_epi16(p0, one), _mm_madd_epi16(p1, one));
                acc[i][j] = _mm_add_ps(acc[i][j], _mm_mul_ps(_mm_cvtepi32_ps(t), _mm_set1_ps(dw * da[i])));
            }
        }
    }

    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            out[i * ldo + j] += hsum128(acc[i][j]);
}
#endif

#if FB_ISA == FB_AVX2
// AVX2 direct path, as mk_i8b on SSE: the formats with integer sub-block scales (dec256u) against Q8_K, vpmaddwd
// applies the scales, int32 sums over the 256 block, one float step per block, the block addresses taken once
// (a loop: unrolled, the 2-row tiles spill); unsigned formats skip the signs, and those with mins (Q2_K, Q4_K, Q5_K)
// add their term per block from the activations' group sums
template <class W, int RM, int RN>
FB_NOINLINE void mk_i8b(const uint8_t* const* a, const uint8_t* const* w, int k0, int k1, float* out, int ldo) {
    __m256 acc[RM][RN];
    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            acc[i][j] = _mm256_setzero_ps();
    for (int k = k0; k < k1; k += 256) {
        const blk_q8_K* ab[RM];
        for (int i = 0; i < RM; i++)
            ab[i] = (const blk_q8_K*)a[i] + k / 256;
        __m256i ia[RM][RN];
        for (int i = 0; i < RM; i++)
            for (int j = 0; j < RN; j++)
                ia[i][j] = _mm256_setzero_si256();
        const typename W::B* wb[RN];
        for (int j = 0; j < RN; j++) {
            wb[j] = &W::blk(w[j], k);
            for (int o = 0; o < (int)sizeof(typename W::B); o += 64)
                _mm_prefetch((const char*)wb[j] + kPF + o, _MM_HINT_T0);
        }

        for (int c = 0; c < 8; c++) {
            __m256i av[RM];
            for (int i = 0; i < RM; i++)
                av[i] = _mm256_loadu_si256((const __m256i*)(ab[i]->qs + 32 * c));
            for (int j = 0; j < RN; j++) {
                __m256i u, g, sc;
                W::dec256u(*wb[j], c, u, g, sc);
                for (int i = 0; i < RM; i++) {
                    const __m256i p = W::kSigned ? _mm256_maddubs_epi16(u, _mm256_sign_epi8(av[i], g)) : _mm256_maddubs_epi16(u, av[i]);
                    ia[i][j] = _mm256_add_epi32(ia[i][j], _mm256_madd_epi16(p, sc));
                }
            }
        }

        for (int j = 0; j < RN; j++) {
            const float dw = W::dsb(*wb[j]);
            for (int i = 0; i < RM; i++)
                acc[i][j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ia[i][j]), _mm256_set1_ps(dw * ab[i]->d), acc[i][j]);
            if constexpr (W::kMin) {
                const float dm = W::dmsb(*wb[j]);
                for (int i = 0; i < RM; i++)
                    acc[i][j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(W::min256(*wb[j], ab[i]->bsums)), _mm256_set1_ps(dm * ab[i]->d), acc[i][j]);
            }
        }
    }

    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            out[i * ldo + j] += hsum(acc[i][j]);
}

// mk_i8c (AVX2), as on SSE: signed formats with one scale per 32 or more against Q8_0, the scale product a scalar;
// formats of small unsigned codes (dec256c) skip the sign handling, less kOff * sum(a)
template <class W, int RM, int RN>
FB_NOINLINE void mk_i8c(const uint8_t* const* a, const uint8_t* const* w, int k0, int k1, float* out, int ldo) {
    constexpr bool uc = requires { &W::dec256c; };
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc[RM][RN];
    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            acc[i][j] = _mm256_setzero_ps();
    for (int k = k0; k < k1; k += 32) {
        __m256i av[RM], sa[RM];
        float da[RM];
        for (int i = 0; i < RM; i++) {
            const blk_q8_0& b = ((const blk_q8_0*)a[i])[k / 32];
            av[i] = _mm256_loadu_si256((const __m256i*)b.qs);
            da[i] = f16(b.d);
            if constexpr (uc) {
                sa[i] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), av[i]), one);
                if constexpr (uc && W::kOff != 1)
                    sa[i] = _mm256_mullo_epi32(sa[i], _mm256_set1_epi32(W::kOff));
            }
        }

        for (int j = 0; j < RN; j++) {
            _mm_prefetch((const char*)w[j] + row_bytes(W::id, k) + kPF, _MM_HINT_T0);
            if constexpr (uc) {
                __m256i cq;
                float dw;
                W::dec256c(w[j], k, cq, dw);
                for (int i = 0; i < RM; i++) {
                    const __m256i t = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(cq, av[i]), one), sa[i]);
                    acc[i][j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), _mm256_set1_ps(dw * da[i]), acc[i][j]);
                }
            } else {
                __m256i q;
                __m256 s, m;
                W::dec256(w[j], k, q, s, m);
                const __m256i u = _mm256_abs_epi8(q);
                const float dw = _mm256_cvtss_f32(s);
                for (int i = 0; i < RM; i++) {
                    const __m256i t = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(av[i], q)), one);
                    acc[i][j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), _mm256_set1_ps(dw * da[i]), acc[i][j]);
                }
            }
        }
    }

    for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++)
            out[i * ldo + j] += hsum(acc[i][j]);
}
#endif

#if FB_ISA == FB_AVXVNNI || FB_ISA >= FB_AVX512VNNI
// VNNI packed int8 path, outer products as on SSE4.2: a vector holds VW columns x 4 k (one dword each),
// vpdpbusd sums whole scale groups in int32 (A biased to unsigned and broadcast 4 bytes per step, the
// column's -128 * sum(q) removes the bias), then one float step per group. No int16 limits, so every format
// uses the same scheme.
#if FB_ISA == FB_AVXVNNI
FB_INLINE vi32 v_dp(vi32 c, vi32 u, vi32 s) {
    return _mm256_dpbusd_avx_epi32(c, u, s);
}
FB_INLINE vi32 v_ldi(const void* p) {
    return _mm256_load_si256((const __m256i*)p);
}
FB_INLINE void v_sti(void* p, vi32 x) {
    _mm256_store_si256((__m256i*)p, x);
}
FB_INLINE vi32 v_bci(int32_t x) {
    return _mm256_set1_epi32(x);
}
FB_INLINE vi32 v_idx8() {
    return _mm256_setr_epi32(0, 8, 16, 24, 32, 40, 48, 56);
}
FB_INLINE vi32 v_gat(const void* p, vi32 i) {
    return _mm256_i32gather_epi32((const int*)p, i, 4);
}
FB_INLINE vi32 v_bias(vi32 sum) {
    return _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(sum, 7));
}
FB_INLINE vf v_ldf(const void* p) {
    return _mm256_load_ps((const float*)p);
}
FB_INLINE vf v_bcf(float x) {
    return _mm256_set1_ps(x);
}
FB_INLINE vf v_ldfu(const float* p) {
    return _mm256_loadu_ps(p);
}
FB_INLINE void v_stf(float* p, vf x) {
    _mm256_storeu_ps(p, x);
}

// 4 x 4 dword transposes within 128-bit lanes: r[i] lane L = dword 4 L + i of z[0..3]
FB_INLINE void tr4x4(const __m256i* z, __m256i* r) {
    const __m256i a0 = _mm256_unpacklo_epi32(z[0], z[1]), a1 = _mm256_unpackhi_epi32(z[0], z[1]);
    const __m256i a2 = _mm256_unpacklo_epi32(z[2], z[3]), a3 = _mm256_unpackhi_epi32(z[2], z[3]);
    r[0] = _mm256_unpacklo_epi64(a0, a2);
    r[1] = _mm256_unpackhi_epi64(a0, a2);
    r[2] = _mm256_unpacklo_epi64(a1, a3);
    r[3] = _mm256_unpackhi_epi64(a1, a3);
}

// q[c]: 8 dwords of column c -> t[d]: dword d of columns 0..7
FB_INLINE void v_tr(const __m256i* q, vi32* t) {
    __m256i r[8];
    tr4x4(q, r);
    tr4x4(q + 4, r + 4);
    for (int i = 0; i < 4; i++) {
        t[i] = _mm256_permute2x128_si256(r[i], r[4 + i], 0x20);
        t[4 + i] = _mm256_permute2x128_si256(r[i], r[4 + i], 0x31);
    }
}
inline constexpr int RMV = 3, NJV = 2;
#else
FB_INLINE vi32 v_dp(vi32 c, vi32 u, vi32 s) {
    return _mm512_dpbusd_epi32(c, u, s);
}
FB_INLINE vi32 v_ldi(const void* p) {
    return _mm512_load_si512(p);
}
FB_INLINE void v_sti(void* p, vi32 x) {
    _mm512_store_si512(p, x);
}
FB_INLINE vi32 v_bci(int32_t x) {
    return _mm512_set1_epi32(x);
}
FB_INLINE vi32 v_idx8() {
    return _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_set1_epi32(8));
}
FB_INLINE vi32 v_gat(const void* p, vi32 i) {
    return _mm512_i32gather_epi32(i, p, 4);
}
FB_INLINE vi32 v_bias(vi32 sum) {
    return _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32(sum, 7));
}
FB_INLINE vf v_ldf(const void* p) {
    return _mm512_load_ps(p);
}
FB_INLINE vf v_bcf(float x) {
    return _mm512_set1_ps(x);
}
FB_INLINE vf v_ldfu(const float* p) {
    return _mm512_loadu_ps(p);
}
FB_INLINE void v_stf(float* p, vf x) {
    _mm512_storeu_ps(p, x);
}

FB_INLINE void tr4x4(const __m512i* z, __m512i* r) {
    const __m512i a0 = _mm512_unpacklo_epi32(z[0], z[1]), a1 = _mm512_unpackhi_epi32(z[0], z[1]);
    const __m512i a2 = _mm512_unpacklo_epi32(z[2], z[3]), a3 = _mm512_unpackhi_epi32(z[2], z[3]);
    r[0] = _mm512_unpacklo_epi64(a0, a2);
    r[1] = _mm512_unpackhi_epi64(a0, a2);
    r[2] = _mm512_unpacklo_epi64(a1, a3);
    r[3] = _mm512_unpackhi_epi64(a1, a3);
}

// q[c]: 8 dwords of column c -> t[d]: dword d of columns 0..15 (columns c, c + 8 share a register meanwhile)
FB_INLINE void v_tr(const __m256i* q, vi32* t) {
    __m512i z[8], r[8];
    for (int c = 0; c < 8; c++)
        z[c] = _mm512_inserti64x4(_mm512_castsi256_si512(q[c]), q[c + 8], 1);
    tr4x4(z, r);   // r[i]: lanes = columns 0-3 dword i, 0-3 dword 4 + i, 8-11 dword i, 8-11 dword 4 + i
    tr4x4(z + 4, r + 4);
    for (int i = 0; i < 4; i++) {
        const __m512i x = _mm512_shuffle_i32x4(r[i], r[4 + i], 0x88), y = _mm512_shuffle_i32x4(r[i], r[4 + i], 0xdd);
        t[i] = _mm512_shuffle_i32x4(x, x, 0xd8);
        t[4 + i] = _mm512_shuffle_i32x4(y, y, 0xd8);
    }
}
inline constexpr int RMV = 6, NJV = 2;
#endif

// a[i]: packed A rows, w[0]: packed W micro-panel (layout in PathI8V)
template <class W, int RM, int NJ>
FB_NOINLINE void mk_i8v(const uint8_t* const* a, const uint8_t* const* w, int k0, int k1, float* out, int ldo) {
    constexpr int G = W::G, S = G / 4;
    const int ng = (k1 - k0) / G;
    vf acc[RM][NJ];
    for (int i = 0; i < RM; i++)
        for (int j = 0; j < NJ; j++)
            acc[i][j] = v_ldfu(out + i * ldo + VW * j);
    const vi32* wp = (const vi32*)w[0];
    for (int gi = 0; gi < ng; gi++) {
        vi32 ia[RM][NJ];
        for (int j = 0; j < NJ; j++) {
            const vi32 c = v_ldi(wp + j);
            for (int i = 0; i < RM; i++)
                ia[i][j] = c;
        }

        wp += NJ;
        for (int s = 0; s < S; s++, wp += NJ) {
            vi32 wq[NJ];
            for (int j = 0; j < NJ; j++)
                wq[j] = v_ldi(wp + j);
            for (int i = 0; i < RM; i++) {
                int32_t a4;
                memcpy(&a4, a[i] + gi * G + 4 * s, 4);
                const vi32 ab = v_bci(a4);
                for (int j = 0; j < NJ; j++)
                    ia[i][j] = v_dp(ia[i][j], ab, wq[j]);
            }
        }

        vf ws[NJ], wm[NJ];
        for (int j = 0; j < NJ; j++) {
            ws[j] = v_ldf(wp + j);
            if constexpr (W::kMin)
                wm[j] = v_ldf(wp + NJ + j);
        }

        for (int i = 0; i < RM; i++) {
            const float* sa = (const float*)(a[i] + (k1 - k0));
            const vf as = v_bcf(sa[gi]);
            for (int j = 0; j < NJ; j++) {
                acc[i][j] = fmadd(cvt(ia[i][j]), mul(ws[j], as), acc[i][j]);
                if constexpr (W::kMin)
                    acc[i][j] = fmadd(wm[j], v_bcf(sa[ng + gi]), acc[i][j]);
            }
        }

        wp += (W::kMin ? 2 : 1) * NJ;
    }

    for (int i = 0; i < RM; i++)
        for (int j = 0; j < NJ; j++)
            v_stf(out + i * ldo + VW * j, acc[i][j]);
}

template <class W, class A> struct PathI8V {
    static constexpr int G = W::G, S = G / 4, RM = G == 16 && RMV > 4 ? 4 : RMV, NJ = NJV, RN = VW * NJ, KC = 512, MC = 128, kWB = 2;
    static constexpr int GB = NJ * (2 + S + W::kMin);   // vectors per group: bias, S steps, s, [m]
    static constexpr bool kAB = true;
    static constexpr auto mk = &mk_i8v<W, RM, NJ>;

    // A row: k1 - k0 int8 biased to unsigned, then per group float scale, [scale * sum(a) for mins]
    static FB_INLINE const uint8_t* pack_a(const uint8_t* row, int k0, int k1, uint8_t* dst) {
        float* sa = (float*)(dst + (k1 - k0));
        const int ng = (k1 - k0) / G;
        alignas(32) float ts[8];
        alignas(32) int32_t t4[8];
        for (int k = k0; k < k1; k += 32) {
            __m256i q;
            __m256 s, unused;
            A::dec256(row, k, q, s, unused);
            _mm256_storeu_si256((__m256i*)(dst + (k - k0)), _mm256_xor_si256(q, _mm256_set1_epi8(-128)));
            _mm256_store_ps(ts, s);
            if constexpr (W::kMin)
                _mm256_store_si256((__m256i*)t4, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), q), _mm256_set1_epi16(1)));
            for (int h = 0; h < 32 / G; h++) {
                const int gi = (k - k0) / G + h;
                sa[gi] = ts[h * S];
                if constexpr (W::kMin) {
                    int sum = 0;
                    for (int u = 0; u < S; u++)
                        sum += t4[h * S + u];
                    sa[ng + gi] = sa[gi] * (float)sum;
                }
            }
        }

        return dst;
    }

    // per group, vectors of VW columns: bias x NJ, (4 k of q) x S x NJ, s x NJ, [m x NJ]
    static FB_INLINE void pack_w(const GemmArgs& g, int n, int k0, int k1, uint8_t* buf, const uint8_t** wp) {
        vi32* o = (vi32*)buf;
        wp[0] = buf;
        alignas(64) float ts[VW * 8], tm[VW * 8];   // column c: 8 per-dword scales at ts[8 c]
        const vi32 idx = v_idx8(), ones = v_bci(0x01010101);
        for (int k = k0; k < k1; k += 32)
            for (int jv = 0; jv < NJ; jv++) {
                __m256i q[VW];
                vi32 t[8];
                for (int c = 0; c < VW; c++) {
                    __m256 s, m;
                    W::dec256(g.W + (size_t)(n + VW * jv + c) * g.ldw, k, q[c], s, m);
                    _mm256_store_ps(ts + 8 * c, s);
                    if constexpr (W::kMin)
                        _mm256_store_ps(tm + 8 * c, m);
                }

                v_tr(q, t);
                for (int h = 0; h < 32 / G; h++) {
                    vi32* go = o + (size_t)((k - k0) / G + h) * GB;
                    vi32 sum = v_bci(0);
                    for (int u = 0; u < S; u++) {
                        v_sti(go + NJ * (1 + u) + jv, t[h * S + u]);
                        sum = v_dp(sum, ones, t[h * S + u]);
                    }

                    v_sti(go + jv, v_bias(sum));
                    v_sti(go + NJ * (1 + S) + jv, v_gat(ts + h * S, idx));
                    if constexpr (W::kMin)
                        v_sti(go + NJ * (2 + S) + jv, v_gat(tm + h * S, idx));
                }
            }
    }
};
#endif

// packed fp32 path: A rows converted to fp32 (f32 used in place), W tile decoded and transposed to [k][RN]
template <class W, class A> struct PathF32 {
    static constexpr int RM = RMO, RN = RNO, KC = 256, MC = 256, kWB = 4;
    static constexpr bool kAB = A::id != T_F32;
    static constexpr auto mk = &mk_f32p<RM, RN>;

    static FB_INLINE const uint8_t* pack_a(const uint8_t* row, int k0, int k1, uint8_t* dst) {
        if constexpr (A::id == T_F32) {
            return row + 4 * (size_t)k0;
        } else {
            float* d = (float*)dst;
            for (int k = k0; k < k1; k += 32, d += 32) {
                fch f;
                decf<A>(row, k, f);
                for (int v = 0; v < NV; v++)
                    st32(d + VW * v, f.v[v]);
            }

            return dst;
        }
    }

    static FB_INLINE void pack_w(const GemmArgs& g, int n, int k0, int k1, uint8_t* buf, const uint8_t** wp) {
        float* d = (float*)buf;
        alignas(64) float t[32];
        for (int jj = 0; jj < RN; jj++) {
            const uint8_t* row = g.W + (size_t)(n + jj) * g.ldw;
            for (int k = k0; k < k1; k += 32) {
                const float* x = t;
                if constexpr (W::id == T_F32) {
                    x = (const float*)row + k;
                } else {
                    fch f;
                    decf<W>(row, k, f);
                    for (int v = 0; v < NV; v++)
                        st32(t + VW * v, f.v[v]);
                }

                float* o = d + (size_t)(k - k0) * RN + jj;
                for (int e = 0; e < 32; e++)
                    o[e * RN] = x[e];
            }
        }

        wp[0] = buf;
    }
};

// Few rows decode on the fly (M == 1 with a one-row tile), more rows use the packed paths. Plain float
// weights decode almost for free, so they stay direct longer (f16 only with F16C). Crossovers measured on
// Zen 3 / AVX2 and Westmere / SSE4.2, where packed int8 wins from 2 rows.
template <class W, class A> void gemm_f32(const GemmArgs& g) {
    constexpr bool sse = FB_ISA <= FB_SSE42;
    constexpr bool cheap = W::id == T_F32 || W::id == T_BF16 || (W::id == T_F16 && !sse);
    const int M = g.m1 - g.m0;
    if (M == 1)
        drive_direct<1, RNF, &mk_f32<W, A, 1, RNF>>(g);
    else if (M <= 2 * RMF || (cheap && M < (sse ? 16 : 32)))
        drive_direct<RMF, RNF, &mk_f32<W, A, RMF, RNF>>(g);
    else
        drive_packed<PathF32<W, A>>(g);
}

template <class W, class A> void gemm_i8(const GemmArgs& g) {
    const int M = g.m1 - g.m0;
#if FB_ISA == FB_SSE42
    // measured on Westmere: one row direct (columns per tile by format); two direct only for the grid formats
    // (|q| <= 64), whose costly decodes make packing for two rows lose; more rows packed
    if constexpr (A::id == T_Q8_K && requires { &W::dec128u; }) {
        constexpr int RN = W::id == T_IQ3_XXS || W::id == T_IQ3_S ? 4 : 2;
        if (M == 1)
            return drive_direct<1, RN, &mk_i8b<W, 1, RN>>(g);

        if (M == 2 && kQmax<W> <= 64)
            return drive_direct<2, 2, &mk_i8b<W, 2, 2>>(g);
    }

    if constexpr (A::id == T_Q8_0 && W::kSigned && !W::kMin && W::G % 32 == 0)
        if (M == 1)
            return drive_direct<1, 8, &mk_i8c<W, 1, 8>>(g);
#elif FB_ISA == FB_AVX2
    // measured on Zen 3: tile shapes by rows and format; 4-row tiles beat packing up to 8 rows, and at any count for the
    // formats with mins (Q2_K, Q4_K, Q5_K: about twice the packed path's speed at 16 - 256 rows)
    if constexpr (A::id == T_Q8_K && requires { &W::dec256u; }) {
        constexpr int RN1 = W::id == T_IQ3_XXS ? 2 : 4, RN2 = W::id == T_IQ4_XS ? 4 : 2;
        if (M == 1)
            return drive_direct<1, RN1, &mk_i8b<W, 1, RN1>>(g);

        if (M == 2)
            return drive_direct<2, RN2, &mk_i8b<W, 2, RN2>>(g);

        if (M <= 8 || W::kMin)
            return drive_direct<4, 2, &mk_i8b<W, 4, 2>>(g);
    }

    // against Q8_0 (one vector a chunk, so no halves to merge) only 4-row tiles beat mk_i8 for 3-4 rows, and the codes
    // path (q2_0) for one or two
    if constexpr (A::id == T_Q8_0 && W::kSigned && !W::kMin && W::G % 32 == 0) {
        constexpr bool uc = requires { &W::dec256c; };
        if ((uc || W::id == T_MXFP4) && M == 1)
            return drive_direct<1, 8, &mk_i8c<W, 1, 8>>(g);

        if ((uc || W::id == T_MXFP4) && M == 2)
            return drive_direct<2, 4, &mk_i8c<W, 2, 4>>(g);

        if (M == 3 || M == 4)
            return drive_direct<4, 4, &mk_i8c<W, 4, 4>>(g);
    }
#endif
    if (M == 1)
        drive_direct<1, RNI, &mk_i8<W, A, 1, RNI, false>>(g);
#if FB_ISA == FB_SSE42
    else
        drive_packed<PathI8O<W, A>>(g);
#elif FB_ISA == FB_AVXVNNI || FB_ISA >= FB_AVX512VNNI
    else if (M < (FB_ISA == FB_AVXVNNI ? 3 : 2))
        drive_direct<RMI, RNI, &mk_i8<W, A, RMI, RNI, false>>(g);
    else
        drive_packed<PathI8V<W, A>>(g);
#else
    else if (M <= 2 * RMI)
        drive_direct<RMI, RNI, &mk_i8<W, A, RMI, RNI, false>>(g);
    else
        drive_packed<PathI8<W, A>>(g);
#endif
}
#if FB_ISA >= FB_AVX512VNNI
template <class W> void gemm_bf16(const GemmArgs& g) {
    drive_direct<4, 4, &mk_bf16<W, 4, 4>>(g);
}
#endif

template <bool F32, bool I8, bool BF16> int reg_generic(Kernel* ks, int isa, uint32_t need) {
    int n = 0;
    for_each(WeightTypes{}, [&]<class W>() {
        if constexpr (F32)
            for_each(FloatActs{}, [&]<class A>() { ks[n++] = { isa, W::id, A::id, need, "f32", &gemm_f32<W, A> }; });
        if constexpr (I8 && W::kInt)
            for_each(IntActs{}, [&]<class A>() { ks[n++] = { isa, W::id, A::id, need, "i8", &gemm_i8<W, A> }; });
#if FB_ISA >= FB_AVX512VNNI
        if constexpr (BF16)
            ks[n++] = { isa, W::id, T_BF16, need | F_AVX512BF16, "bf16", &gemm_bf16<W> };
#endif
    });

    return n;
}

}
