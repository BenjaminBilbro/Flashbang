#pragma once
// GPU ops for the QFN dense path (rt/ops.cu). f32 activations, row-major [rows][n]. All launch on stream st.
#include "../src/std.h"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

// per-step metadata (device copy per wave and stage): token rows are segments of sequences, each with a state slot.
// Ops that mix positions within a sequence read it, so a captured graph serves every step with the same T.
constexpr int MT = 256, MS = 64;        // tokens, segments / logit rows per step
constexpr int MTX = 2048, MSX = 128;    // longer steps at most (GLM, M5N)
inline int step_tokens = MT;            // GLM's (step_tokens: MT to MTX)
inline int step_rows = MS;

// The KV cache is a pool of pages of KP tokens, the same page numbers on every GPU (each holds its own attention
// layers' rows of a page). A sequence's pages, in order, are its page table: position p is row p % KP of page
// table[p / KP]. KPS pages bound the configurable context.
constexpr int KP = 128;     // tokens per KV page
constexpr int KPS = 8192;   // pages per sequence at most (1048576 tokens)
inline int context_tokens = 32768;
inline float yarn_factor = 1.f;
inline int yarn_original = 262144;

// QSA's indexer (RUNTIME.md 2.1): keys mean-pooled over blocks of IBLK tokens. A query past ITOP complete blocks
// attends to the ITOP blocks its indexer scores best, and to its incomplete tail; before that, to everything.
constexpr int IBLK = 4;                 // tokens per block
constexpr int ITOP = 512;               // blocks a query keeps
inline int idx_stride(int ctx) {        // floats a query's scores take
    return (ctx / IBLK + 4) / 4 * 4;
}
constexpr int IHEADS = 4, IDIM = 128;   // indexer q heads (one k head), head size
// a page's indexer region, one layer: KP raw keys, then KP / IBLK block keys, then each token's rotary position (3 floats)
constexpr int IPAGE = (KP + KP / IBLK) * IDIM + 3 * KP;

// The recurrent state (GDN state, conv tails, n-gram history) of the first n2 slots has more than one buffer (MTP
// drafts): nb for the first nc of them (an MTP chain's), 2 for the rest. The kernels also write the state after each
// of a segment's tokens from ckpt on, but its last, to the next buffers in turn, so a step that keeps its first acc
// tokens of n continues from buffer (buf + acc) % (its buffers) (acc < n), a rejected draft falling back to the state
// before it. Slot s's buffers: sbuf_count of them from sbuf_first.
struct Meta {
    int T;      // tokens
    int nseg;   // segments
    int nlog;   // logit rows
    int n2;     // slots with more than one state buffer
    int nc;     // of them, the first ones with nb (the rest: 2)
    int nb;     // state buffers of such a slot (2: one draft a step)

    // per token
    int pos[MTX];     // position in its sequence
    int slot[MTX];    // its sequence's slot
    int tseg[MTX];    // its segment
    int rp[MTX][3];   // rotary position (t, row, col); the three are equal for text

    // per segment
    int s0[MSX];      // first row
    int sn[MSX];      // rows
    int sslot[MSX];   // slot
    int sbuf[MSX];    // the slot's current state buffer
    int ckpt[MSX];    // first checkpoint token: the state after it and each later token but the last goes to the
                      // next buffers in turn (-1: none)
    int poff[MSX];    // its first entry in page

    int lrow[MSX];         // rows whose logits are computed
    float rope_factor;     // YaRN
    int rope_original;
    int npages;
    int page[MSX * KPS];   // packed page tables; only npages entries travel to the GPU
};

__host__ __device__ inline int sbuf_count(int s, int n2, int nc, int nb) {
    return s < nc ? nb : s < n2 ? 2 : 1;
}
__host__ __device__ inline size_t sbuf_first(int s, int n2, int nc, int nb) {
    const size_t x = (size_t)nc * (nb - 2);   // the chain slots' extra buffers
    return s < nc ? (size_t)s * nb : s < n2 ? 2 * (size_t)s + x : (size_t)s + n2 + x;
}

inline size_t meta_bytes(const Meta& m) {
    return offsetof(Meta, page) + (size_t)m.npages * sizeof(int);
}
inline void meta_init(Meta& m) {
    m.npages = 0;
    m.nb = 2;
    m.rope_factor = yarn_factor;
    m.rope_original = yarn_original;
}

// y[r] = x[r] / rms(x[r]) * w[(r % wmod)] (w may be null), rows of n with strides ldx / ldy
void op_rms(const float* x, int ldx, float* y, int ldy, const float* w, int wmod, int rows, int n, float eps, cudaStream_t st);
// op_rms (wmod 1) then op_sigmul(y, z) in one launch: the GDN output's gated norm (z rows of ldy, as y)
void op_rms_gate(const float* x, int ldx, float* y, int ldy, const float* w, int rows, int n, float eps, const float* z, cudaStream_t st);
// Y[M][N] = X[M][K] W[N][K]^T, W float type wt: 0 f32, 1 f16, 2 bf16. unit > 0: a GEMV at any M, K split down to unit a block
void op_gemvf(const void* W, int wt, const float* X, float* Y, int M, int N, int K, cudaStream_t st, int unit = 0);
// the same on the tensor cores at any M, K % 32 == 0. H > 1: H such matrices one after the other in W, rows X[M][H][K], Y[M][H][N]
void op_gemmf(const void* W, int wt, const float* X, float* Y, int M, int N, int K, int H, cudaStream_t st);
// Y[M][N] += X[M][K] W[N][K]^T, W bf16, K % 32 == 0
void op_gemmb_add(const void* W, const float* X, float* Y, int M, int N, int K, cudaStream_t st);
// decode-sized bf16 GEMV, M <= 8: Y1[M][N1] = X W1^T and (N2 > 0) Y2[M][N2] = X W2^T in one launch; false if not applicable.
// silu1 > 0: then Y1 = op_silu_scale(Y1, silu1) in the same launch
bool op_gemvb(const void* W1, int N1, float* Y1, const void* W2, int N2, float* Y2, const float* X, int M, int K, cudaStream_t st,
              float silu1 = 0);
void op_silu_scale(float* x, size_t n, float scale, cudaStream_t st);
// The ops with a template parameter S are QFN's, shaped by a model's shape struct (model/qwen-*.h; rt/ops.cu instantiates
// them for each): S::D a branch's width, S::NB branches, S::NE experts, S::TOPK of them a token, S::FF an expert's width.
// GR read tail: x[t][i] = mean_c sigmoid(G[t][c][i]) * Rh[t][c][i]
// Optional s: also transform the inject logits to 2 sigmoid(s / NB).
template <class S> void op_gr_mix(const float* G, const float* Rh, float* x, int T, cudaStream_t st, float* s = nullptr);
// A GR read of T rows over q8_0 weights in fewer launches, for shapes with HR 256, NB 4 and D a multiple of 1024:
// Rh = R normed per branch (weights w), a = SiLU(Rh W^T / NB), s = 2 sigmoid(Rh Wi^T / NB) (Wi may be null); aq, as: scratch for
// Rh's int8 activations. Then x = op_gr_mix of G = a W^T and Rh. The same bits as the ops they replace.
template <class S> void op_gr_down(const float* R, const float* w, const void* W, const void* Wi, float eps, float* Rh, int8_t* aq,
                                   float* as, float* a, float* s, int T, cudaStream_t st);
template <class S> void op_gr_up(const void* W, const float* a, const float* Rh, float* x, int T, cudaStream_t st);
// the abliteration's edit of a matrix W that writes to the residual stream (RUNTIME.md 2.7), while abliterated is on:
// directions b_j, scaled so that (I - sum_j b_j b_j^T) W is the edited matrix
inline bool abliterated = false;
struct Edit {
    const float* b = nullptr;   // [k][D] (null: none)
    int k = 0;
    bool on() const { return b && abliterated; }
};
// s = 2 sigmoid(s / NB); R[t][c][i] += s[t][c] * y[t][i], y as the edit leaves it
template <class S> void op_gr_inject(float* s, int T, cudaStream_t st);
template <class S> void op_gr_write(float* R, const float* s, const float* y, int T, cudaStream_t st, const Edit& e = {});
// causal depthwise conv (kernel 4) over each segment's tokens of C channels, then SiLU; the slot's tail (at
// tail + slot * tstride) holds the 3 previous inputs, oldest first
void op_conv_silu(float* x, float* tail, size_t tstride, const float* w, int T, int C, const Meta* m, cudaStream_t st);
// the undo log of a slot's drafts (the dense models): the slot has one state buffer, and a segment with drafts leaves in it
// the state after its first token, and its drafts' rows in the slot's log. The slot's next segment runs the log's first sbuf
// rows, the drafts that stood, before its own. A row of one layer: [qkv after the convolution | b gv | a gv | qkv before it]
struct UndoLog {
    float* p = nullptr;   // the layer's first row of slot 0
    size_t stride = 0;    // floats per slot
    int row = 0;          // floats per row
};
void op_conv_silu(float* x, float* tail, size_t tstride, const float* w, int T, int C, const UndoLog& u, const Meta* m, cudaStream_t st);
// L2-normalize `heads` heads of hd at the start of each token row (row stride ld)
void op_l2heads(float* x, int T, int ld, int heads, int hd, cudaStream_t st);
// gated delta rule over each segment's tokens with its slot's state (S + slot * sstride); qkv rows
// [q 16x128 | k 16x128 | v gv x128], v head h uses k head h % 16
// the state S is in format sfmt (0 f32, 1 f16, 2 bf16; the math is f32), sstride in elements
void op_gdn(const float* qkv, const float* b, const float* a, const float* A, const float* dtb, void* S, int sfmt, size_t sstride, float* y,
            int gv, int T, const Meta* m, cudaStream_t st);
void op_gdn(const float* qkv, const float* b, const float* a, const float* A, const float* dtb, void* S, int sfmt, size_t sstride, float* y,
            int gv, int T, const UndoLog& u, const Meta* m, cudaStream_t st);
// the drafts' rows into the log, after op_gdn (op_conv_silu logs its inputs itself)
void op_undo_log(const float* qkv, const float* b, const float* a, int gv, int T, const UndoLog& u, const Meta* m, cudaStream_t st);
void op_sigmul(float* y, const float* z, size_t n, cudaStream_t st);
// NeoX rotary on the first rd (64) dims of each row; row r is token r / heads at its rotary position. Interleaved M-RoPE
// (sections 11, 11, 10): pair i turns with the position's component i % 3 (t, row, col), one value for text
void op_rope(float* x, int rows, int ld, int heads, int rd, float base, const Meta* m, cudaStream_t st);
// KV cache element formats; kvstride and the cache offsets are in elements
enum { KV_F32, KV_F16, KV_BF16, KV_E4M3 };
inline int kv_bytes(int kvt) {
    return kvt == KV_F32 ? 4 : kvt == KV_E4M3 ? 1 : 2;
}
// K/V rows of the T tokens into their pages (page p at Kc + p * kvstride, [KP][nkv][256], format kvt) at their positions
void op_kv_append(const float* k, const float* v, void* Kc, void* Vc, size_t kvstride, int kvt, int nkv, int T, const Meta* m,
                  cudaStream_t st);
// causal attention of each query over its sequence's pages up to its position (nh q heads, nkv kv heads, 256), or
// only over the blocks op_idx_select kept and its tail (sel, may be null); out *= sigmoid(gate in qg). At most nseg
// segments; tmp: (MT + 2) * 8 * nh * 258 floats, sets (with sel): op_idx_select's scores, which it overwrites (large enough
// up to 14 q heads a KV head)
void op_attn(const float* q, const void* Kc, const void* Vc, size_t kvstride, int kvt, int nh, int nkv, const float* qg, float* out, int T,
             int nseg, int ctx, const Meta* m, const int* sel, cudaStream_t st, float* tmp, float* sets = nullptr);
// the T tokens' raw indexer keys (IDIM each) into their pages (page p's region at Ic + p * IPAGE); then the key of each
// block a token completes: the mean of its raw keys, RMS-normed with kn, rotated (64 dims) at the block's first position
void op_idx_append(const float* k, float* Ic, const float* kn, float eps, float base, int T, const Meta* m, cudaStream_t st);
// per query past ITOP complete blocks: the ITOP blocks with the best sum over heads of relu(q_h . key) (ties to the
// earlier block), in order, into sel[t * ITOP ..]; else sel[t * ITOP] = -1. q: IHEADS x IDIM a token, normed and rotated;
// scores: (MT + 2) * idx_stride(ctx) floats
void op_idx_select(const float* q, const float* Ic, int* sel, int T, int nseg, int ctx, const Meta* m, cudaStream_t st, float* scores);
// x += y (n floats): a residual
void op_add(float* x, const float* y, size_t n, cudaStream_t st);
// y[t] -= sum_j b_j (b_j . y[t]), rows of D floats ld apart: the matrix's output as the edited one's (nothing without an edit)
void op_edit(float* y, int ld, const Edit& e, int T, int D, cudaStream_t st);
// the same on the way into the residual, y left as it is: x[t] += edited y[t], T rows of D floats (op_add without an edit)
void op_add_edit(float* x, const float* y, const Edit& e, int T, int D, cudaStream_t st);
// x = y (n floats) as a kernel: a copy inside a graphed function (rt/graphs.h replays kernels only, a cudaMemcpyAsync
// there would run once, while recording, and never again)
void op_copy(float* x, const float* y, size_t n, cudaStream_t st);
// x[i] = y[i] (n[i] 4-byte words each) for 4 copies in one kernel: as op_copy, also into mapped host memory
struct Copies {
    void* x[4];
    const void* y[4];
    int n[4];
};
void op_copies(const Copies& c, cudaStream_t st);
// y *= silu(z): the gated norm's gate of llama.cpp's qwen35 GDN (QFN's is a sigmoid, op_sigmul)
void op_silumul(float* y, const float* z, size_t n, cudaStream_t st);
// transfer formats between devices: f32 <-> f16 (bf = 0) or bf16 (bf = 1)
void op_to_half(const float* x, uint16_t* y, size_t n, int bf, cudaStream_t st);
void op_from_half(const uint16_t* x, float* y, size_t n, int bf, cudaStream_t st);
// out[i] = R[m->lrow[i]] for i < n (rows of ld floats)
void op_gather_rows(const float* R, int ld, int n, float* out, const Meta* m, cudaStream_t st);
// out[i] = x[idx[i]] for i < n (rows of ld floats; idx on the device)
void op_gather_idx(const float* x, int ld, const int* idx, int n, float* out, cudaStream_t st);
// R[t][c] += y[t] for the NB branches c (the MTP layer's input: the embedding branch on every stream)
template <class S> void op_add_streams(float* R, const float* y, int T, cudaStream_t st);
// out[r] = the first index of the maximum of row r (rows of n floats), through map[] if given; prob[r] (if given) its
// softmax probability. With scratch (rows * ARGMAX_SCRATCH floats) many blocks share a row: wide rows (a vocabulary)
constexpr int ARGMAX_SCRATCH = 64 * 3;
void op_argmax_rows(const float* x, int rows, int n, const int* map, int* out, cudaStream_t st, float* prob = nullptr,
                    float* scratch = nullptr);
// sampling candidates of rows of n logits: a radix select over the floats' order keys (two levels of CAND_BITS bits)
// finds the highest key threshold with at least k values at or above it; those values (a superset of the top k: the
// excess shares the threshold's top 22 key bits) go up to cap a row into val / idx in no order, their number into count
// (more than cap: incomplete). Scratch: hist rows * CAND_BINS (zero, left zero), sel rows * 3
constexpr int CAND_BITS = 11, CAND_BINS = 1 << CAND_BITS;
void op_sample_cand(const float* x, int rows, int n, int k, uint32_t* hist, uint32_t* sel, int cap, float* val, int* idx, int* count,
                    cudaStream_t st);
// out[i] = the bf16 row inv[ids[i]] of table (rows of n; zeros for -1), i < rows: chained MTP drafts' embeddings
void op_embed_rows(const uint16_t* table, const int* inv, const int* ids, int rows, int n, float* out, cudaStream_t st);
void op_swiglu(float* g, const float* u, size_t n, cudaStream_t st);
// y[t] = yr[t] (the CPU's experts, mapped host memory in format yrt (0 f32, 1 f16, 2 bf16), read only if *nmiss)
// + yg[t] (if yg) + sigmoid(gs[t]) * ys[t]
// With R and inject weights s, write the sum directly into the residual, as the edit leaves it; y is unused.
template <class S> void op_moe_combine(float* y, const void* yr, int yrt, const int* nmiss, const float* yg, const float* ys,
                                       const float* gs, int T, cudaStream_t st, float* R = nullptr, const float* s = nullptr,
                                       const Edit& e = {});
// MoE on the GPU: top TOPK of NE router logits with softmax weights; plan the resident experts (slot[e] >= 0) as
// groups for cu_gemv_grouped, each's rows in token order (pos[t * TOPK + k]: the assignment's row, -1 if not resident;
// nmiss: how many are -1);
// gate|up rows -> SwiGLU; yg[t] = sum over resident k of wts * yd[pos]
template <class S> void op_topk(const float* lg, int T, int* ids, float* wts, cudaStream_t st);
template <class S>
void op_moe_plan(const int* ids, const int* slot, int T, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss, cudaStream_t st);
void op_patch(const int64_t* p, int n, cudaStream_t st);   // n (address, value) pairs, mapped host memory
template <class S> void op_route(const float* lg, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off, int* rows,
                                 int* pos, int* nmiss, cudaStream_t st);
template <class S> void op_swiglu_rows(const float* gu, float* h, int rows, cudaStream_t st);
template <class S> void op_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st);
// n-gram gate per branch: vt = alpha * v, u = RMSNorm(vt) * nc
template <class S> void op_ple_gate(const float* R, const float* kk, const float* v, const float* nq, const float* nk, const float* nc,
                                    float* vt, float* u, int T, float eps, cudaStream_t st);
// R += SiLU(conv4 dilated 3 over u, with the slot's 9-token history per channel at hist + slot * hstride) + vt, per
// segment; w is [ch][4], f16 or (f32) f32
template <class S> void op_ple_conv(float* R, const float* vt, const float* u, float* hist, size_t hstride, const void* w, bool f32, int T,
                                    const Meta* m, cudaStream_t st);

// ---- the vision encoder (rt/vision.h): f16 activations (f32 sums), the residual in f32
// y (f16) = (x - mean) / sqrt(var + eps) * w + b, per row of n
void op_layernorm(const float* x, void* y, const float* w, const float* b, int rows, int n, float eps, cudaStream_t st);
// bf16 -> f16 in place
void op_f16_from_bf16(void* p, size_t n, cudaStream_t st);
// Y[M][N] = X[M][K] W[N][K]^T + b on the tensor cores, X and W f16 (N % 64 == 0, K % 32 == 0); epi: 0 Y f32, 1 Y f32 +=
// (a residual), 2 Y f16, 3 Y f16 after GELU (tanh form), 4 Y f16 with the encoder's 2-D rotary embedding on the q and k
// heads (rows: patches in merge order, px a row; columns 2i, 2i + 1 of a head: its pair (i, i + 36); base 10000, turned
// by the patch's row for i < 18, by its column after), 5 Y f16 after GELU (erf form), 6 Y f16 with Inkling's 2-D rotary
// embedding on its q and k heads of 64 (rows: the CLS token at (0, 0), then patch (x, y) of rows of px at (x + 1, y + 1);
// columns 2i, 2i + 1 of a head a pair, base 10000 over 32, turned by x for i < 16, by y after)
void op_hgemm(const void* X, const void* W, const float* b, void* Y, int M, int N, int K, int epi, int px, cudaStream_t st);
// an RGB image (h x w x 3 bytes) as f16 rows of 16 x 16 patches ([3][16][16], (v / 255 - 0.5) / 0.5), each twice (1536
// wide: for split weights), in merge order: the 2 x 2 blocks of patches row-major, each block's patches row-major
void op_vis_patches(const uint8_t* img, int h, int w, void* out, cudaStream_t st);
// X += the learned position embeddings (a side x side grid of rows of n) resized bilinearly (corners aligned) to the
// py x px patch grid, in merge order
void op_vis_pos(const float* table, int side, int py, int px, float* X, int n, cudaStream_t st);
// full attention of every patch over every patch, per head (f16 tensor cores): out rows of heads x hd (16 x 72, or 16 x 64)
void op_vis_attn(const void* qkv, void* out, int n, int heads, int hd, cudaStream_t st);
