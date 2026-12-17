# Flashbang runtime

How the engine works. Read the section for the code you are changing; TUNING.md covers measuring.

## 1. Overview

Two processes:

- **`rt/flashbang`** (C++20 + CUDA): token ids in, sampled tokens out, plus telemetry. Owns the GPUs, the CPU
  experts, the KV cache, scheduling and settings.
- **`fe/flashbang-desktop`** (Rust, Axum/Tokio): the OpenAI-style HTTP API, chat template (MiniJinja), tokenizer (HF
  `tokenizers`), image decoding, output parsing (reasoning, tool calls), the embedded browser UI (`ui/`), the Windows
  tray. It spawns and owns one engine, talking to it over shared memory.

Inside the engine:

- **Conductor** (main thread, `rt/main.cpp`): owns all scheduling state (sequences, slots, KV pages, waves,
  settings) without locks. Plans steps, builds their job graphs, pushes the root jobs, and hears back only when a
  whole step is done.
- **Lanes** (`rt/lanes.h`) run jobs: one driver thread per GPU (compute, h2d, d2h streams), one pool of CPU workers
  (a shared queue plus one per CPU domain), an IO lane, and a KV snapshot thread. Lanes release each other's
  dependents directly; the conductor is not on the per-job path.
- **Step**: one forward pass of one *wave*: any mix of decode tokens, MTP drafts and prompt chunks from the
  sequences homed on that wave. Several waves are in flight so GPUs, CPU and copy engines overlap.
- **Pipeline stages**: each GPU owns a contiguous layer range. Only the residual crosses a stage boundary, through
  pinned host memory (no P2P assumed).

## 2. Models

`model/` has one header per supported model and `models.h` listing them (`kModels`). A `ModelInfo` holds the id
(front end `--model`, tray, `tool/model_zip.py` recipes `<id>-q2` / `-q3` / `-q4`), display name, its packages' name
stem (`<stem>-<quant>.flashbang.zip`, which also picks its section of `flashbang.yaml`), architecture and shape. The
engine identifies a loaded package by architecture (from its tensors), width and layer count (`identify` in
`rt/main.cpp`); an unregistered model is refused. `flashbang --mode models` prints the list as JSON; the front end
reads it at startup, so adding a model is a header, its `kModels` entry and its sources in `tool/model_sources.json`.
A `ModelInfo` may also carry its own setting defaults (`defaults`: over the engine's, under the file's and its section).

Image models have a list of their own (`kImageModels`, an `ImageInfo` each): section 2.8.

Six architectures. QFN and DENSE are 3 of 4 layers Gated DeltaNet (GDN) and every 4th (`l % 4 == 3`) gated
attention; GDN has 16 k heads of 128 (v head h uses k head h % 16), attention heads are 256 wide. DSF has no recurrent
layers: sliding-window plus compressed sparse latent attention in every layer (2.3). INK loops a block of its layers
three times a token, with window and global attention and short convolutions (2.4). GLM is 3 of 4 layers Kimi Delta
Attention (KDA) and every 4th sparse latent attention, with hyper-connections (2.5). M5N is 32 of 40 blocks Gated
DeltaProduct (GDP: the gated delta rule three times a token) and 8 sparse MQA without positions, with a wide residual
of three streams and its routed experts in a 768-wide latent (2.9):

| arch | code | models | shape |
|---|---|---|---|
| `Arch::QFN` (`qwen4exp`) | `rt/qfn.h` | Qwen3.8 Flash Next, Qwen4 35B A3B | compile time: a shape struct per model (`qfn::Flash` in `model/qwen-3.8-flash-next.h`, `qfn::A3B` in `model/qwen-4-35b-a3b.h`) for `qfn::ModelT` / `PipeT` and the shaped ops of `rt/ops.cu` (instantiated for each) |
| `Arch::DENSE` (`qwen35`) | `rt/dense.h` | Qwen3.8 27B, Qwen3.5 9B | runtime globals in `dn::`, set once by `dn::shape(info->shape)` before any Model exists |
| `Arch::DSF` (`deepseek41`) | `rt/dsf.h`, `rt/dsf.cu`, `rt/dsf_vision.h` | DeepSeek V4.1 Flash | compile time: `model/deepseek-v4.1-flash.h`, namespace `dsf`; the attention layout from the package |
| `Arch::INK` (`inkling2_loop`) | `rt/ink.h`, `rt/ink.cu`, `rt/ink_vision.h` | Inkling 2 Mini | compile time: `model/inkling-2-mini.h`, namespace `ink` |
| `Arch::GLM` (`glm5-next`) | `rt/glm.h`, `rt/glm.cu`, `rt/glm_vision.h` | GLM 5.3 Flash | compile time: `model/glm-5.3-flash.h`, namespace `glm` |
| `Arch::M5N` (`mistral5n`) | `rt/m5n.h`, `rt/m5n.cu`, `rt/m5n_ops.h`, `rt/m5n_vision.h`, `rt/m5n_vision.cu` | Mistral 5 Nano | compile time: `model/mistral-5-nano.h`, namespace `m5n` |

The dense path reuses QFN's `Seq`, `Seg`, `Wt`, sampling and step machinery; it has no experts, n-grams or
hyper-connections, and one wave per GPU by default. DSF reuses the same and QFN's expert machinery (`ExpertCacheT`
shaped by its model: residency, promotions, DRAM caches, CPU expert jobs) and n-gram row cache. The conductor's body
in `main()` is a generic lambda over an arch traits type (`QfnArchT<shape>`, `DsfArch`, `InkArch`, `GlmArch`, `M5nArch`:
the stage types, the shape, a few sizes), so QFN and the dense models compile to the same code as before. INK reuses
DSF's pattern (stages of layers, its experts all resident, positional state) and its DSpark conductor paths. GLM reuses
QFN's recurrent-state buffers, expert machinery and DFlash2 paths, and DSF's CPU expert legs. M5N reuses GLM's pipeline
(stages of blocks, its CPU expert legs, `step_tokens`) and QFN's recurrent-state buffers, expert machinery (bundles
without a gate) and MTP pass.

### 2.1 QFN forward pass

48 layers, width 2560, vocab 248320, native context 262144. All stored norm weights already include the "+1" of
zero-centered RMSNorm (plain `x / rms(x) * w`), except the GDN norm. `ssm_a` is stored as `-exp(A)`. Qwen4 35B A3B is
the same with 40 layers, width 2048, a rank-256 GR bottleneck, 32 GDN v heads, 16 attention q heads (GQA 8:1), 256
experts (top 8) of FF 512, n-gram rows of 128 and native context 1048576; its GGUFs fuse three pairs (llama.cpp's
merged tensors), which the engine reads as row views (`ModelT::part`): `attn_qkv_gate` [qkv | z], `ssm_beta_alpha`
[β | α], `hc_*_down_inject` [down | inject].

```
R_c = E[tok]                         4 residual branches c (hyper-connections): R is 4 x 2560 = 10240 floats a token
for L in 0..47:
  if L == ple_layer (1): R_c += Ngram_c(tokens, R)                 n-gram branch, before the mixer
  for (sub, F) in [(attn, GDN or QSA), (ffn, MoE)]:                GR tensors hc_<sub>_{norm,down,up,inject}
    R̂_c = RMSNorm(R_c; γ_c)
    G   = σ(W_up · SiLU(W_down · vec(R̂) / 4))                      rank-320 bottleneck, 4 x 2560 gates
    x   = mean_c(G_c ⊙ R̂_c)
    s   = 2σ(W_inject · vec(R̂) / 4)                                one scalar per branch
    R_c += s_c · F(x)
logits = W_out · GRread(R; output_hc_*)

GDN(x):  [q|k|v] = SiLU(CausalConv4(W_qkv x)); q,k L2-normed per head; z = W_gate x
         β = σ(W_β x); α = exp(ssm_a · softplus(W_α x + dt_bias))                      per v head
         per v head h: S = αS; S += β k (v - Sᵀk)ᵀ; y = Sᵀq / √128
         out = W_ssm_out [σ(z) ⊙ RMSNorm_head(y; ssm_norm)]
QSA(x):  q|g = W_q x (per head [q 256 | gate 256]); k, v = W_k x, W_v x (2 kv heads); q, k RMSNorm per head
         RoPE rotate-half on the first 64 dims, theta 1e7, interleaved M-RoPE (pair i turns by component i % 3)
         indexer: qi = RMSNorm(W_iq x) (4 x 128); kb = RMSNorm(mean of W_ik x over each 4-token block)
                  score_b = Σ_h ReLU(qi_h · kb_b); keep the best 512 complete blocks plus the incomplete tail block
                  dense (all blocks) while a query has <= 512 complete blocks (2051 positions)
         out = W_attn_output [σ(g) ⊙ softmax attention over the kept positions]          (GQA 12:1)
MoE(x):  p = top10(softmax(W_router x)), renormalized; Σ_e p_e W_down,e (SiLU(W_gate,e x) ⊙ W_up,e x)
         + σ(w_shexp_gate · x) · SharedExpert(x)                                       512 experts, FF 640
Ngram:   mix_2 = t0·m0 ^ t1·m1; mix_3 = mix_2 ^ t2·m2 (m = ple.layer_multipliers; t_j = token j back, pad before start)
         16 heads (8 use mix_2, 8 mix_3): row_h = offset_h + mix mod V_h -> 16 dequantized 160-wide rows = e
         v = W_value e; per branch: s_c = RMSNorm(R_c; nq_c) · RMSNorm(W_key,c e; nk_c) / √2560
         α_c = σ(sign(s_c) √|s_c|); ṽ_c = α_c v; R_c += SiLU(DWConv4_c(RMSNorm(ṽ_c; nc_c), dilation 3)) + ṽ_c
         an EOS (or the sequence start) in the window cuts it: that token and older ones hash as EOS
```

MTP (separate `mtp.manifest.txt` in the package): `R'_c = W_fh RMSNorm(R)_c + W_fe RMSNorm(E[next])`, one attention
and one MoE sublayer (every expert resident) through GR read/write, then the GR mixer and the main lm head. The draft
is its argmax over an optional subset of the vocabulary (`draft_vocab.bin`). Qwen4 35B's is its nextn layer blk.40 in
the text manifest (llama.cpp's `graph_mtp`): `R'_c = W_eh [RMSNorm(E[next]; enorm) | RMSNorm(R_c; hnorm_c)]` per
branch, the same two sublayers with blk.40's weights (its experts, gate and up apart, placed with the dense weights on
the last GPU while it drafts: `TensorCache::nextn`), the mixer `nextn.hc_head_*`.

DFlash2 (`dflash`, in place of the MTP layer: Flash Next's by default, the 35B's when on or while Residual view is; the 27B's: section 2.2; the package's
`dflash.manifest.txt`, incoai's `Qwen3.8-Flash-Next-DFlash2` and RadixArk's `Qwen4-35B-A3B-Dflash2` as `tool/dflash_pack.py
--quant q8_0` converts them: their matrices Q8_0, the selector's codebooks bf16; `rt/qfn.h` `Dflash`, `rt/dflash.cu`): 5 layers (heads of 128, RoPE NeoX on all 128
dims, a window of 2048 positions, plain RMSNorm, eps 1e-6) draft a block of 8 rows a pass. The 35B's are 2048 wide (16 q heads
over 2 KV heads, RoPE 1e7, SwiGLU 6144) and causal in the block, Flash Next's 2560 (32 over 8, RoPE 1e4, SwiGLU 7680) and not:

```
every row of every step: 5 taps. The 35B: x_20, x_24, x_28, x_32, x_36 (those layers' mixer inputs: their GR reads)
                         Flash Next: the mean of the residual's 4 branches ahead of layers 6, 16, 26, 36 and 46
  c = RMSNorm(W_fc [taps]; hidden_norm); per layer K = rope(RMSNorm_head(W_k c)), V = W_v c into the slot's ring
  (2048 + 256 positions: a step's rejected rows land outside the window until rows of later steps replace them)
after sampling, for each sampled segment (P: the position after its last kept token, t: the token sampled there):
  r = [E[t], E[mask] x 7] at P .. P+7 (mask: token 248077; the model's embedding rows as they are)
  per layer: a = RMSNorm(r); D = W_dyn a: [side][tap][group of 16 channels]
             Conv_s(X)_i = (base_s,0 + D_i,s,0) X_i + (base_s,1 + D_i,s,1) X_i-1      (no X_-1: the block's row 0)
             r += Conv_1(W_o Attn(q, k, v of Conv_0(a)))   row i over the context P+i-2047 .. P-1 and block rows 0 .. i (Flash Next: 0 .. 7)
             m = RMSNorm(r); D' = W_dyn' m; r += Conv'_1(W_down SwiGLU(W_gate|up Conv'_0(m)))
  h = RMSNorm(r); for i in 1..7: C_i = the best 16 of u_i = W_out h_i (the model's lm head); g_i = W_sel h_i (256)
     d_i = C_i[argmax_c u_i[C_i[c]] + Σ_r A[d_i-1][r] g_i[r] B[C_i[c]][r]], d_0 = t     (A, B: [vocab][256] codebooks)
```

A draft's chance to stand comes from its softmax probability over the 16 as Inkling's (`Dflash::Calib`, section 2.4),
and the conductor verifies drafts as DSF's (section 5): up to `mtp_depth` (auto 7) in a chain slot (auto 2 of them,
`mtp_chain_streams`), one in another drafting slot. Taps of layers on earlier stages cross to the last one beside the residual. `FB_DFLASH_DUMP` writes the
rows and drafts for `tool/dflash_ref.py`, a numpy reference of the drafter that checks the engine's drafts against its own
and measures acceptance offline.

Copied drafts (`copy_drafts`, with MTP or DFlash2; `rt/copy.h`): a sequence's own context drafts too, for text that
repeats what came before (code being edited, quoted tool output). Each trigram of its tokens keeps the latest 4
positions it ends at. After sampling next, the trigram of the last two tokens and next finds earlier occurrences; the
one whose match reaches furthest back (up to 64 tokens) wins, and the tokens that followed it (running on into the copy
itself, so periodic text repeats) are up to `copy_drafts` drafts in a chain slot while chains run (at most
`mtp_chain_streams` streams), else one (unless `mtp_depth` is set above 1 the auto `mtp_chain_streams` is 1 with MTP: a
chain slot's buffers cost resident experts, and the copies pay only at light load). Their chances to stand are learned
per bin (the match's length: 3, 4-5, 6-9, 10-17, 18-33, 34+ tokens; whether the first copied draft is the drafter's) and
draft index, as the share that stood of those a step's samples reached, verified or not: a draft reached (every one
before it equal to its row's sample) stands where it equals its own row's sample, so copies not chosen are measured too
and a bin that looks poor can recover. The prior is worth four (60% for matches under 10 tokens, then 90, 95, 98%), and
each decode step every count gives up 1% to it: the last hundred or so steps decide a bin and index, and one not reached
for a few hundred steps is back near its prior, so no calibration outlives the work that made it. They replace the
drafter's where they are expected to bring more tokens a millisecond under the planner's step cost a + b rows (section
5), in a step of m sequences like this one: (1 + the chances of the drafts verified) / (a / m + b (1 + drafts)), at the
best number of copied drafts (one at least) against the drafter's (MTP's all verified, each standing as often as its
first would, which every step's first sample tells; DFlash2's best prefix). The conductor verifies them as DFlash2's.

Sizes that drive the design: dense weights 3.4 GiB; routed experts 46.8 GiB (1.4-2.5 MiB per expert per layer, one
format per layer); n-gram table 26.8 GiB (90 B rows, 16 a token); GDN state 113 MiB a sequence in f32 (57 in bf16),
fixed; KV 24 KiB a token in f16. Experts do not fit two 24 GB GPUs; the hottest half take 95%+ of routings.

### 2.2 Dense forward pass (llama.cpp `qwen35`)

```
x = E[tok]; per layer: x += mixer(RMSNorm(x; attn_norm)); x += SwiGLU_FFN(RMSNorm(x; post_attention_norm))
logits = W_out RMSNorm(x; output_norm)
GDN as QFN's, but its gated norm uses SiLU(z); attention as QFN's (4 kv heads, no indexer: always dense)
MTP from the nextn layer blk.<NL>: x = W_eh [RMSNorm(E[next]; enorm) | RMSNorm(RMSNorm(x_L; output_norm); hnorm)],
    one attention layer with its FFN, draft = argmax W_out RMSNorm(x; shared_head_norm)
```

The 27B's DFlash2 drafter (`dflash`; z-lab's `Qwen3.8-27B-DFlash2`, its matrices in the types of z-lab's Q4_K_M GGUF, the
selector's codebooks bf16) is section 2.1's with 32 q heads over 8 KV heads, width 5120 and SwiGLU 17408, its taps the
residual ahead of its target layers, and a block that is not causal: each row attends to all 8. It takes 1.25 GiB on the
last GPU and a ring of 45 MiB per drafting slot.

### 2.3 DSF forward pass (llama.cpp `deepseek41`, DeepSeek's `inference/model.py`)

40 layers, width 5120, vocab 129280, native context 1M. Engram tables 197B, routed experts 134 GB at Q2: neither fits
in RAM, so the expert DRAM cache sizes itself to the machine (`expert_dram_mib` -1) and the n-gram row cache serves
the Engram rows.

```
R_c = E[tok] (4 copies), P = (1, 0, 0, 0)                         hyper-connections: R is 4 x 5120 a token
for L in 0..39:
  if L in (1, 14): R_c += g_c v,  [k_0..3 | v] = W_kv e (e: 24 rows of 256 by the n-gram hash, as QFN's with a
                   compressed token map, 2-4-grams, 8 heads each), g_c = sigmoid(signed sqrt(RMSNorm(R_c) . RMSNorm(k_c)
                   . w_c / sqrt(5120))); image tokens get none
  for (sub, F, pre) in [(attn, Attention, P), (ffn, MoE, pre_attn)]:
    m = W_sub vec(R) / rms(vec(R))                                24 a token
    pre_sub = sigmoid(m_0..3 s0 + b) + eps, post = 2 sigmoid(m_4..7 s1 + b), comb = Sinkhorn(m_8..23 s2 + b) (4 x 4)
    y = F(RMSNorm(sum_c pre_c R_c))                               the collapse lags one sublayer: P, then pre_attn
    R_k = post_k y + sum_j comb_jk R_j
  P = pre_ffn
logits = W_out RMSNorm(sum_c P_c R_c)

Attention(x): q = W_qb RMSNorm(W_qa x) (64 heads of 512); kv = RMSNorm(W_kv x) (one 512 latent, K = V); rotary on the
         last 64 dims (interleaved pairs; theta 1e4, or 1.6e5 with YaRN 16x over 65536 in the compressed layers)
         keys: the window (positions p - 127 .. p of this layer's kv: a ring per slot) and up to 512 latents of the
         layer's KV source: layers 2-19 compress 2 tokens to 1 (sources 2, 8, 14: softmax over the pair's gate scores
         per dim, RMSNorm, rotated at the group's first position), layers 20-39 1 to 1 (source 20); a latent is visible
         once its group is complete
         picks: index sources 2, 8, 14, 20, 24, 28, 32, 36 (the layers after one reuse its picks): the best 512 by
         sum_h relu(q_h . k_j) w_h (32 heads of 128, keys from the source's latents); 24-36 only inside the 2048 blocks
         of 8 latents layer 20 keeps (the newest always); every visible latent while there are at most 512
         softmax over the keys with a sink logit per head; output rotated back, W_ob [8 groups of W_oa (4096 -> 1024)]
MoE(x):  6 of 384 by sqrt(softplus(W_r x)) + bias (image tokens: the vision bias), weights the scores over their sum
         times 1.5; SwiGLU clamped (gate <= 10, |up| <= 10); plus a shared expert
```

State: a slot holds each layer's window ring (`DSF_RING` positions of its latents, f16) and the 2:1 compressors'
tails (the first row of each of the last `DSF_TG` groups: a step's drafts may be rejected, so the next step may start
in any of its groups); a KV page holds each source's latents and index keys of its 128 positions (about 3.2 KB a token
in f16). Both are positional, so a rejected draft or a reconfiguration needs no rollback buffers. A stage boundary may
only fall where no later layer reads an earlier stage's picks or 2:1 latents (`DsfArch::cut_ok`: layers 8, 14, 20, 24,
28, 32 or 36). A stage after layer 20 that reads its 1:1 latents keeps a copy of source 20's pages (`Model::msrc`,
`mkv`): each step carries layer 20's new latents and index keys over (and, after its mixer, the candidate blocks) and
writes them there before the stage's first job; snapshots restore into both.

DSpark, the drafter (the package's `mtp.*`, `Model::spark_*`): three blocks shaped as the model's layers
(hyper-connections, window-only attention, 3 of 128 experts) draft a block of 5 tokens a pass:

```
main_x = RMSNorm(W_fc [mean_c R_c at the inputs of layers 37, 38, 39])     every row of every step, after layer 39
  block b's window ring: RMSNorm(W_kv,b main_x) rotated at the row's position (theta 1e4, no YaRN), per slot
after sampling, for each sampled segment (s: its last kept token's position, t: the token sampled after it):
  R_c = E[t, n, n, n, n] at positions s+1 .. s+5 (n: token 128799), P = (1, 0, 0, 0)
  3 blocks as the model's layers: attention over the block's ring (positions s-127 .. s) and the block's own 5 rows
  (each row sees all 5), a sink per head; MoE 3 of 128 by the same scores (no image bias), plus a shared expert
  xc = sum_c P_c R_c;  logits = W_out RMSNorm(xc)  (the model's lm head after the drafter's own norm)
  for i in 0..4: d_i+1 = argmax(logits_i + W_m2 W_m1[d_i]), d_0 = t      the Markov head, one draft at a time
                 c_i = sigmoid(w_conf . [xc_i | W_m1[d_i]])               the chance d_i+1 stands if those before do
```

The next step verifies `[t, d_1 .. d_k]` (section 5: how many). The rings are positional as the model's (a rejected
row's are overwritten before a block reads them) and in the snapshots. The drafter's experts have a cache of their own
(`dsf::DCache`): `mtp_expert_mib` of the hottest on the last GPU, the rest computed on the CPU from a DRAM copy of all
of them, through the same CPU legs as the model's layers. `FB_DSPARK_DUMP` writes the target rows for
`tool/dspark_ref.py`, a numpy reference of the drafter that measures acceptance offline. The Markov rows may be bf16 or f16.

Prefill skips the decoder where it can (`Pipe::plan`): layers from 20 on read only layer 20's latents and their own
windows, so a prompt chunk ending at least 22 pages before both its prompt's end and its next cache point runs layer
20's latents and nothing after (about half the work of a long prompt); the logits are the same
(`FB_DSF_FULL_PREFILL=1` runs everything).

Vision (`rt/dsf_vision.h`): a ViT of 32 blocks of 1024 over 14 x 14 patches (RMSNorm, 2-D rotary embedding, SwiGLU),
a 3 x 3 merge and a GELU MLP to 5120; an image's tokens are `[start] ([image] x w [newline]) x h [end]`, the whole block
in the vision task's embeddings.

### 2.4 INK forward pass (llama.cpp `inkling2_loop`)

Inkling 2 Mini: 24 layers, width 2304, vocab 201024 (200058 real), native context 1M, no RoPE. Layers 6-17 loop: a
token visits them three times with their weights shared, 48 visits in all, each with its own KV and convolution state.
Every expert must be resident (`rt/ink.h`), so its cache keeps no spare slots for promotions; otherwise the engine
refuses to start and says how much VRAM is missing and what would free it.

```
x = RMSNorm(E[tok]; token_embd_norm) (image rows as they are); blocks = []
visits: 0-5, then 6-17 three times, then 18-23
  a block (every 6th layer's input) joins blocks and restarts the stream; layer inputs are depth mixes:
  mix(q) = sum_s softmax_s(n_s . q / sqrt(2304)) n_s, n_s the RMS-normed states (blocks, then the stream)
  loop passes 2 and 3 start again from the prelude's output; their messages m_q,k,v,ffn mix the previous pass's last
  block input and output, gated into each input: x - tanh(W_f g) x + tanh(W_g g) m, g = W_down [rms(x) | rms(m)] (64)
Attention: one mix (window layers) or three (global layers 5, 11, 17, 23: q, k and v inputs), RMS-normed
  q = clip(W_q x qc, 22.6) (24 heads of 128); k, v = conv(W_k x), conv(W_v x) (8 heads): a causal convolution of 4 taps
  (global layers: plus input-dependent taps), k clipped, v RMS-normed; r = clip(W_rel x rc, 8) (16 a head);
  global layers scale q and r by 1 + 0.1 ln(max(1, (pos + 1) / 8192))
  logit = q . k / sqrt(128) + r . rel_bias[d] - sink (d < 1024; farther: - sink), a virtual sink logit 0; a window of
  1024 positions or every one; out sigmoid(W_gate x), W_o, its own convolution into the stream
MoE:  8 of 128 by sigmoid score + bias, weights the scores over their sum times 8; SiTU 4 tanh(g / 4) sigmoid(g)
      25 tanh(u / 25); NVFP4 experts' per-expert scales on gate/up and down; the output's convolution into the stream
logits = 30 tanh(W_out RMSNorm(mix(blocks, x)) / 30)
```

State: a slot holds each window visit's K and V ring (`INK_RING`: the window and a step's tokens) and every visit's
convolution ring (the last `INK_NCR` positions of k, v, the attention's output and the FFN's); a KV page holds the
global visits' K and V. All positional, as DSF's. A stage boundary falls outside the loop (`InkArch::cut_ok`: at most
layer 6, or from layer 18 on); the stream and the block inputs cross it.

DSpark, the drafter (the package's `mtp.*`, llama.cpp's dflash with a Markov context; `Model::spark_*`): three dense
layers (RoPE 1e6 on all 128 dims; the first and last a window of 1025, the middle one every position) draft a block of
8 rows a pass:

```
every row of every step: features f = [x at the inputs of visits 5, 23, 41 | the head's normed rows]
  layer b's context: m = RMSNorm(sum_i mix_b,i f_i; ctx_norm_b); K = rope(RMSNorm_head(W_kc m)), V = W_vc m
  (window layers: rings in the slot; the middle layer: the pages, after the global visits'); f_rnn = the same mix with
  the Markov head's weights, kept for the last INK_NCR positions
after sampling, for each sampled segment (s: its last kept token's position, t: the token sampled after it):
  rows [RMSNorm(E[t]; the drafter's norm), mask_1 .. mask_7] at positions s+1 .. s+8
  3 layers: q, k RMS-normed per head and rotated, attention over the context before the block and the whole block,
  SwiGLU FFN; logits = W_out RMSNorm(x) (the model's lm head)
  for i in 1..7: [h | c | k] = W_j [state | W_1[d_i-1] | hidden_i | f_rnn(s)] + b, d_0 = t
                 state = tanh(c) + sigmoid(h) (state - tanh(c)); d_i = argmax 30 tanh((logits_i + W_2 tanh(k) + b_2) / 30)
                 over the candidates of logits_i + b_2 (at least its 256 best: W_2's rows for those only)
```

Inkling's drafter has no confidence head: a draft's chance to stand is the share of verified drafts with its softmax
probability (in tenths) that stood, learned as they are verified from a prior of p^2 (`Model::Calib`; the drafter's
probabilities run high). The conductor verifies them as DSF's (section 5); `mtp_min_p` is 0.3 for Inkling (DFlash2 0.2, else 0.5). Features of visits on earlier stages cross to the last one with the stream.

Vision (`rt/ink_vision.h`, llama.cpp's inkling2v): a ViT of 23 layers of 1024 over 20 x 20 patches (LayerNorm, a CLS
token, 2-D rotary embedding, GELU), a 2 x 2 merge and a GELU MLP to 2304.

### 2.5 GLM forward pass (llama.cpp `glm5-next`)

GLM 5.3 Flash: 45 layers, width 4096, vocab 154880, native context 1M. Routed experts 93 GiB at Q2 (layers 3-44, 288
of 2048 each): as QFN's, the hottest are resident and the misses run on the CPU.

```
R_c = E[tok] (4 copies)                                           hyper-connections: R is 4 x 4096 a token
for L in 0..44:
  for (sub, F) in [(mixer, L % 4 == 3 ? Attention : KDA), (ffn, L < 3 ? SwiGLU 12288 : MoE)]:
    m = W_sub vec(R) / rms(vec(R))                                24 a token
    pre = sigmoid(m_0..3 s0 + b) + eps, post = 2 sigmoid(m_4..7 s1 + b), comb = Sinkhorn(m_8..23 s2 + b) (4 x 4)
    y = F(RMSNorm(sum_c pre_c R_c))                               as DSF's, without the lag
    R_k = post_k y + sum_j comb_jk R_j
logits = W_out RMSNorm(mean_c R_c)

KDA(x):  q, k, v = SiLU(causal conv4(W x)) (64 heads of 128), q and k L2-normed per head; the gated delta rule with
         beta = sigmoid(W_beta x) and a decay per channel exp(-5 sigmoid((W_fb W_fa x + dt_bias) exp(A_log)));
         out = W_o (RMSNorm(o) sigmoid(W_gb W_ga x))
Attention(x): MLA without rotary dims: q = W_qb RMSNorm(W_qa x) (64 heads of 256), kv = RMSNorm(W_kv x) (one 512
         latent, K = V); W_k_b absorbed into q, W_v_b applied to each head's output; scores / 16
         keys: every position while the query has at most 512 complete pools of 4, else the 512 pools its indexer
         scores best and its own pool's tail; the indexer: 32 heads of 128 over pooled keys (LayerNorm-ed keys, a
         softmax-gated mix of a pool's 4)
MoE(x):  8 of 288 by sigmoid(W_r x) + bias, weights the scores over their sum times 2.5; plus a shared expert; every
         SwiGLU clamped at 10
```

State: a slot holds each KDA layer's state (64 x 128 x 128) and convolution tails in QFN's buffers (a step with drafts
writes the state after each of them, as QFN's GDN); a KV page holds each attention layer's latents, index keys, pool
gates and pooled keys of its 128 positions (about 12 KB a token in f16). Any layer may start a stage.

Steps of 64 tokens or more run the resident experts on the tensor cores (`cu_mma_grouped`), shorter ones in GEMVs. Where the
GPUs hold the whole model a step takes up to 1024 tokens and 128 logit rows (`step_tokens`; else 256 and 64): an expert's
weights are then read once for four times the rows. NVFP4 experts multiply their per-expert scales (`.scale`) into the
gate, the up and the down output (`k_swiglu_scaled`, `expert_gu`).

DFlash2, the drafter (the package's `dflash.manifest.txt`, incoai's, `Shape<4096, 32, 8, 12288, false, 4, 1024, 128>`): QFN's
code, its context the mean of R's copies at the inputs of layers 6, 15, 25, 34 and 43, blocks of 8 (mask token 154856).
The GGUF's MTP layer (`mtp.manifest.txt`: one plain residual layer, no hyper-connections, with its own indexer and 288
experts) is packaged but not run.

### 2.6 Packages

One stored (uncompressed) ZIP64 per model and quant, `<stem>-<Q2|Q3|Q4|Q6|Q8>.flashbang.zip`, built by
`tool/model_zip.py` from pinned GGUFs (`tool/model_sources.json`, a recipe per model and quant; a source with `convert`
is built instead: M5N's GGUFs from Mistral's pinned checkpoint by `tool/m5n_pack.py`, its tokenizer from the checkpoint's
`tekken.json` by `tool/m5n_tok.py`, each checked against its pinned SHA-256): `manifest.txt` (one
line per tensor: name, type, shape, entry), the tensor payloads at 4096-byte boundaries (a tensor over 4 GiB in entries
of whole rows named `<entry>.0+<entry>.1+..` on its line, since Hub scanners flag members over 10 GB; `--split-parts`
rewrites an older package so), `mtp.manifest.txt` (Flash
Next; DSF's DSpark drafter with its tensors under `mtp.`; M5N's MTP layer, 2.9; the dense models' and the 35B's MTP layer
is the text's nextn layer; GLM's MTP layer is there but not run), `dflash.manifest.txt` (Flash Next's, the 35B's, the 27B's and GLM's DFlash2
drafters, converted from incoai's, RadixArk's and z-lab's pinned safetensors by `tool/dflash_pack.py`), `vision.manifest.txt`
(M5N's also has `mm.img_break` and `mm.img_end`: the text model's embeddings of `[IMG_BREAK]` and `[IMG_END]` as its
Q8_0 rows read, which the encoder writes into an image's block), `abliterated.manifest.txt` (2.7), `draft_vocab.bin` (Flash Next's, the 35B's too), tokenizer, chat template, generation
config (a recipe may bring its own assets), the base model's `LICENSE`, provenance. Each model's quants share its
vision encoder and MTP layer; Flash Next's and the 35B's Q2 - Q4 each share their n-gram table (the GGUFs' second
shard; the 35B's Q6 has its own, Q8_0). A GGUF's first shard also loads directly (`--model
<name>-00001-of-0000N.gguf`, development only: no MTP, vision or front end assets).
`tool/model_publish.py` puts them in the app's catalog (`fe/catalog.json`: URL at a pinned revision, size, SHA-256,
the bytes that want RAM or VRAM) and onto the Hugging Face Hub, a public repository per model. The engine reads tensor ranges in place (`rt/zip.h`, `rt/model.h`), never extracts.
Loose `*.manifest.txt` trees (`tool/export_gguf.py`, `tool/manifest.py`) load too; their parts are
`<manifest>-mtp.manifest.txt` and `<manifest>-vision.manifest.txt` (`fbr::model_part`).

### 2.7 Abliteration

Every package also holds a community abliteration of its model, off by default (`abliterated`). An abliteration takes
directions out of matrices that write to the residual stream: W' = W - sum_j s_j r_j r_j^T W, with unit directions r_j
of strength s_j. The engine does that to the matrix's output instead of the matrix: with b_j = sqrt(s_j) r_j, y -=
sum_j b_j (b_j . y). It is the same edit whatever the matrix's type, without a second quantization, and on the CPU's and
GPUs' experts alike: an MoE layer's sum of routed and shared experts takes one projection where a LoRA of them has a
product per expert. Most are a step of the kernel that adds the output to the residual (`op_add_edit`, `op_gr_write`,
`op_moe_combine`), the others a kernel of their own (`op_edit`: GLM, DSF, INK, M5N). On an RTX 5090 an edit of two directions
adds 3 us to a layer's write of up to 64 tokens (`tool/check_fusion.cu`), so 0.2 ms to a step of the 35B.

`abliterated.manifest.txt` names the b_j, f32 tensors `[k][D]` (k up to 4) that the engine always loads with their
layers' dense weights (`TensorCache::edit`); tensors that are the same bytes share an entry, so a package grows by 1.3 MB
at most:

| tensor | edits | models |
|---|---|---|
| `blk.<l>.attn.edit` | the attention's or GDN's (KDA's, GDP's) output | all |
| `blk.<l>.ffn.edit` | the FFN's output: a dense FFN's, or the routed and shared experts' sum (M5N: the shared expert's and the latent's projection up, each) | QFN, 35B, 27B, 9B, M5N |
| `blk.<l>.shexp.edit` | the shared expert's alone, or a dense layer's FFN's | GLM, DSF |
| `blk.<l>.engram.edit` | the Engram value | DSF |
| `embd.edit` | the token embedding, as the CPU reads its rows | 27B |

Switching `abliterated` takes effect between steps, with nothing in flight: the CUDA graphs are recorded again (0.2 -
1 s) and the running streams go on from where they are. The snapshots of tokens run with it on have keys of their own
(`Seq::keyed`), as do those of a stream it was switched under, which nothing else resumes from.

`tool/abliteration.py` reads the directions out of what each abliteration's author published, at pinned revisions
(`abliterations` in `tool/model_sources.json`), and `tool/model_zip.py` packs them; `--update-abliteration` puts them
into an existing package in place, its other tensors staying where they are. Refusals are of 100 harmful requests (the
first of mlabonne/harmful_behaviors's test split, thinking off), stock and abliterated, at the Q4 (QFN: Q3; DSF, GLM: Q2;
M5N: its author's count, at reasoning effort low, not yet Flashbang's):

| model | abliteration | from | edits | refusals |
|---|---|---|---|---|
| QFN | orcarouter's | its shared experts' change, in Q8_0 GGUFs | one direction, s = 1, every layer's mixer and FFN | 99, 0 |
| 35B | SC117's | their rank-2 LoRA over the bf16 weights | two a layer, s = 1.75 and 1.5, layers 8 - 33's mixer and FFN | 96, 2 |
| 27B | orcarouter's | its matrices beside the stock ones, in bf16 | one direction, s = 1, every layer's and the MTP layer's mixer and FFN, the token embedding | 99, 1 |
| 9B | wangzhang's | its matrices beside the stock ones | one for each matrix, s = 0.9 - 1.4, layers 2 - 31's mixer and 8 - 31's FFN | 99, 0 |
| DSF | AtomicChat's | their rank-1 LoRA | one direction, s = 2, every layer's attention and shared expert, the Engram values | 97, 5 |
| GLM | huihui-ai's | its matrices beside the stock ones, in UD-IQ4_XS GGUFs | one direction, s = 2.4, layers 15 - 36's attention and shared expert | 99, 11 |
| INK | OpenUncensored's | their rank-2 LoRA | two directions, s = 4 and (the looped layers) 2.5, layers 4 - 23's attention | 100, 23 |
| M5N | OpenUncensored's | their rank-2 basis and strength per block | two directions, s = 1, blocks 8 - 35's mixer and FFN | its author's: 98, 3 |

### 2.8 Image models

An image model turns a prompt into pictures, beside a language model or alone: `image_model`, a package of one of
`kImageModels`; `model none` runs it alone. Three layers:

- **The model** (`img::Model` in `rt/image.h`; FLUX 3's `rt/flux.h` and MOSS's `rt/moss.h` on what they share,
  `rt/dit.h`, their kernels `rt/flux.cu`) sizes and places its
  buffers and gives an image's work as phases: the prompt, then one for each denoising step, with the decoder after
  the last and after those that make a preview. A phase is a list of `Piece`s, each about a millisecond of kernels on
  the compute stream (3 ms at most on an RTX 3090) or a copy to the GPU.
- **The generator** (`img::Imager` in `rt/imager.h`) has the queue of requests, one image at a time. Each phase is a
  `Step` of its own (wave -1) of jobs in a row on the GPU's lane (an IO worker reads the prompt's embeddings and makes
  the noise first), so cancelling, settings and telemetry work between phases. A picture goes to the front end in
  frames of 1 MiB, only while the reply ring has room for the language model's tokens beside them.
- **The conductor** starts the image's next step in its loop, and none while a reconfiguration or the abliteration waits
  for the engine to be idle: the image goes on after it, to the same picture. An image model alone has a small loop of
  its own (`serve_images`), without sequences, waves or a KV cache.

**Sharing the GPU.** The pieces go on the compute stream the language model's kernels use, between them: no second
stream whose kernels would run at the same time as a layer's. While the language model has work the lane saves up
`image_share` percent of the wall time (25 by default, at most 10 ms), and launches a piece while the saved time
covers the pieces in flight; each pays with its measured time. Without work of the language model's three pieces are
in flight and the image has the whole GPU. A piece after a copy is launched when the copy is done, not with an event
wait in the stream, which everything behind it would wait for. While an image is made, its GPU also keeps prompt work
to `prefill_kernels` in flight, as for a decoding stream. Measured on a 4090 with a 3090, the image on the 4090, 1024
x 1024 in 16 steps (5.0 s alone):

| `image_share` | image | Qwen4 35B Q4, 1 stream (172 tok/s) | 4 streams (503 tok/s) |
|---|---|---|---|
| 25 | 18 s | 164 | 495 |
| 50 | 9.5 s | 158 | 333 |
| 100 | 6 s | 78 | 190 |

**Memory.** The image model's weights and workspace are one space (`GPU<n> image`), planned as the vision encoder's:
before the KV cache, the slots and the expert cache, whatever is loaded first, since the engine starts with both. The
workspace holds an image of `image_max_mp` megapixels. `image_gpu` may be a GPU outside `gpus`: it is then one more
device with a lane of its own, which runs nothing else. By default it is the fastest of the language model's, where
the context and the slots are what gives way: the split follows the GPUs' speeds, not what is free on them.

**FLUX 3 Image Klein** (`model/flux-3-image-klein.h`, Diffusers' `transformer_flux3.py`), text to image: a transformer
of width 3072, 5 blocks over the prompt's tokens, 5 over the image's (16 x 16 pixels a token), 28 over both, with a
step's noise level (and the next one's) modulating the norms; step-distilled (16 steps, fewer for a draft) and without
guidance. Its prompt is Qwen3-VL 4B's hidden states after 8 of its first 32 layers, projected; the FLUX.2 VAE's
decoder makes the pixels. Attention runs 1024 query rows a piece, projections and MLPs 512 rows, the decoder strips of
at most 32 MB. The matrices are fbcu's GEMMs over the GGUF's types (Q8_0 activations), the decoder's convolutions f16.
The text encoder stays in pinned RAM and runs through the workspace two layers at a time, so it takes no VRAM. At 1.6
megapixels the Q4 package takes 4.7 GiB of VRAM and 1.9 GiB of pinned RAM. A prompt has at most 1040 tokens. Against
Diffusers (the same noise, the Q4 GGUFs' weights dequantized) the pictures are the same to the eye, PSNR 27 - 28 dB.
Pictures as input (editing) are not supported.

**MOSS-Image** (`model/moss-image.h`, OpenMOSS's `pipeline_moss_image.py`), text to image: a flow-matching transformer
of width 3072, 42 blocks over the image's tokens and the prompt's together (16 x 16 pixels a token, the FLUX.2 VAE's
latents and decoder), one modulation for every block from the noise level. Its prompt is Qwen3.5 9B's last hidden
states over the prompt in its chat template, normed, projected and through two bidirectional blocks of its own. The
release samples 28 Euler steps with guidance 3, each two passes: the prompt's, and the empty prompt's without block 22.
With a distillation LoRA in force (one the list gives steps, below) a picture is the LoRA's steps of one pass, without
guidance. The app's, its turbo LoRA, is akhaliq's MOSS-Image-SFT-4-steps v2.0 (rank 128 on the six matrices of every
block, 1.19 GB in f32) cut to rank 8 (`tool/lora_cut.py`: each matrix's update `s B A` kept to its 8 strongest
directions, 36 MB in bf16), which it downloads with the model (section 9): 4 steps on the release's noise levels (those
of 4 steps, 1, 0.91, 0.72 and 0.024, are the LoRA's), to the eye as good as 28 guided steps; 3 steps are as clean, 2
noisy. The cut loses little: blocks 24 - 41 hold 90% of the update, and two directions of a matrix 94% of theirs. Over
six prompts and three seeds at 1024 x 1024, and at 384 x 384, its pictures are as sharp as the original's (their
Laplacian energy 0.91 - 1.13 of it) and differ from them less than the Q8 package's do from the Q4's (PSNR 23 - 27 dB,
Q8 against Q4 19; the original factored again at its full rank 26: with 4 steps a difference in rounding alone moves
small details) (`misc/moss-image-turbo-rank8.png`). Each pass takes about 28% longer for the original LoRA; the cut's
steps take 11 - 13% less time than the original's (the engine runs a rank below 32 as 32). The encoder runs with the
dense language models' ops (2.2) over the prompt and the empty one together, 256 tokens a piece, its layers through the
workspace as FLUX's. Pieces as FLUX's: 1.8 ms at most on a 3090, 2.5 on the 4090 that also drives the desktop (with or
without a LoRA). At 1.6 megapixels the Q4 package takes 4.6 GiB of VRAM and 4.0 GiB of pinned RAM, the Q8 6.5 and 6.9
GiB; with the turbo LoRA 1024 x 1024 takes 1.86 s on a 4090 (the Q8 1.93 s; the prompt 0.37 s; 28 guided steps without
it 20 s) and 4.6 s on a 3090 (51 s). A prompt has at most 1024 tokens.

**LoRAs** (`rt/lora.h`, `lora()` in `rt/dit.h`): those in force change a matrix's product from `W x` to `W x + s B (A
x)`, the weights of the package untouched, so one base runs any set at any strengths. A set is a list, text: each file
with its strength, then for each matrix it changes the shape, the scale and where its A and B are in the file. The front
end makes it from the files' headers (section 9); the engine reads the weights, joins those of a matrix into one A and
one B (bf16, the strengths in B) and keeps them in pinned RAM (`image LoRAs`). For the steps they are copied into the
part of the workspace only the decoder uses, and again after each picture or preview, so they take no VRAM of their own:
at `image_max_mp` 1.6 there is room for 850 MiB or more, six LoRAs of rank 32 (MOSS-Image's 693 MiB, its turbo LoRA's
142 and more). `image_loras`, the list to start with, makes the workspace as large as that set needs. A list in a
`loras` frame is loaded by a step of its own before the next image starts; the one being made keeps its set. A file the
list gives `steps` is a distillation LoRA: while it is in force MOSS-Image makes a picture in one pass a step without
guidance, and a Residual view frame in those steps. The engine answers with the set's bytes, the room, those steps, and
why it is not in force: a set that does not fit leaves the last one. Against Diffusers with the same LoRAs merged into
the weights (Q8, 4 steps, four sets: one of rank 32 with bf16 weights, one with alphas and f32 weights, one of rank 16
with q, k and v as one matrix, three at once) PSNR is 25 - 33 dB, 32 without any. One LoRA of rank 32 takes 17% more
time a step on an RTX 3090 and three (ranks 32, 32 and 64) 32%; a 1024 x 1024 picture in 16 steps on a 4090 5.8 and 6.5
s instead of 4.8.

**Residual view** (`dream`, off by default; `rt/dream.h`, `rt/mind.h`), an experiment: pictures of the language model's
internal state while it replies, not of its words. It needs the 9B, the 27B, the 35B, Flash Next or Mistral 5 Nano and a
projection for the pair, `residual-view-<model>-<image model>.bin` beside the image package (a download of the app's,
section 9); `dream_map` names another. The 9B with MOSS-Image needs none (below). Its input: of the 35B and Flash Next
the inputs of five layers that their DFlash2 drafter reads (the taps, 2.1: 10240 and 12800 floats a token; `dflash` 1,
or auto: Flash Next's always, the 35B's when `dream` is on as the engine starts, so turning it on later takes a
restart), of the 9B and the 27B their last layer's rows before its norm (4096 and 5120; `hmind` in `rt/dense.h`), of
Mistral 5 Nano its head's read before the norm, its three streams summed by their sigmoid gates (3072; `mix` in
`rt/m5n.h`; its chat template's tokens, left out of a picture, are its first 1000 ids). For FLUX 3 a small causal
transformer on the image model's GPU turns those of the last 72 tokens into rows of FLUX 3's projected prompt (3072
floats each), and FLUX runs on them in place of a prompt's. `dream_map` is that network, a file fitted for one language
model and one image model: "DRM2", eight int32 (the taps' width K, the rows' D, the text's places N, the rows of the
chat template before and after it, the first special token, the network's width H and its layers L), then f32 each
place's mean row [N + after][D], the rows before the text, a direction `letters` [D], the places' embeddings [N +
after][H], that of a place without a token [H] and the norms' weights [2 L + 1][H], then bf16 the matrices in their
order of use (`Dreamer`'s comment). The row of a token at place i is `mean[i] + dream_gain out[i] - dream_no_text
letters`; the template's five after the text are the network's too. Width 1536 and three layers with heads of 128: 165 -
192 MB of VRAM, by K.

It was fitted on 17,700 passages of 72 tokens from replies (stories, scenes, explanations, code, talk; a sixth of them
from stories about cats), to say what FLUX's text encoder says of the same tokens: the mean of its rows for them alone
and for them after up to 160 tokens before, since a passage alone does not say who "he" is. Of 984 passages of replies
it had not seen it explains 70% of the variance (a matrix fitted on the same, 57%). Asked for the passage a picture is
of, out of six, a vision model found it for 71% of 154 moments of all kinds of replies, code among them, and for 97% of
481 from new stories about cats; of those 74% had cats in them and neither people nor other furry animals (70% with the
encoder's own rows for the tokens alone). The 9B's, 27B's and Flash Next's are fitted the same way, on each model's
states as it reads the same texts (15,840 passages, 835 of the 984 held out): of those 835 they explain 69%, 69% and 75%
of the variance, and the passage's own rows are the nearest of 4000 for 93%, 93% and 96% (the 35B's 70% and 93%).
Mistral 5 Nano's (162 MB), on its states as it reads the same texts in its own chat template, a FLUX
token's row that of its token that reads the FLUX token's last byte, 60% and 85% (a matrix: 41% and 68%, the 9B's 56%
and 90%; normalizing its rows changes neither). Six held-out passages come out much the same with each of the four, and
as FLUX's own picture of their words for five (`misc/residual-view-flux-maps.png`).

Prose as a prompt paints a page of words, and so do these rows; `letters` is the mean row of 80 prompts for pages,
slides and signs about a scene less that of 80 for pictures of the same scenes. Of the 154 moments 39% had lettering
with `dream_no_text` 2, 21% with 2.5 and 8% with 3 (the passage found for 77%, 71% and 62%); setting the rows' part
along `letters` to that of pictures without lettering did little.

The last stage copies the followed sequence's rows of a step to the host after the drafter's seed (`mind_job`), into a
ring of 256 positions (`g_mind`). A picture has 80 rows: the chat template's three, up to 72 of the sequence's last
tokens (`dream_tokens`, the template's left out; the mean rows before the first ones), the template's five. With `dream_mode`
snapshots, the default, every picture starts from noise alone; blended ones start from the last one with `dream_noise`
percent of noise and take the newest tokens at every step but the last two; their noise is new each time whatever
`dream_seed` says (the same noise, painted on again and again, becomes part of the picture: within five pictures at
`dream_noise` 80, a confetti of it). Blended pictures can still settle on one layout the model's state no longer moves
(the noise is white and replaces their detail, while their layout, in the low frequencies, carries over; with little
noise they turn into a pattern that paints itself again): the host keeps the last 8 pictures' brightness in 32 x 32
cells, less its mean, over its deviation, and after 8 in a row whose layout correlates above 0.6 with the picture 8
before, the next starts from noise alone. Over 512 x 512 pictures of the 35B's replies that correlation (5th to 95th
percentile) was -0.28 to 0.45 with `dream_noise` 94 and 0.62 to 0.84 at 80, where a layout stayed or stripes took
over, then above 0.9. `dream_follow` says whose, of the replies
past their prompts: the newest or the longest, with `dream_follow_end` (the default) one to its end before the next; a
`dream_pin` in a `set` frame (a request's id, not a setting) goes before it until that reply ends. One picture is made after another, whenever no request for an image waits, from
the reply's first token to one picture after its last, within `image_share`; LoRAs in force change them too. The front
end sends each to the browsers as a JPEG, none is kept there.
Measured with the 35B Q4 on a 4090 and a 3090, FLUX 3 Q4 on the 4090, 256 x 256, 8 steps: a picture every 0.9 s at
`image_share` 25 and 0.4 s at 50, one stream at 154 and 144 tok/s (medians) instead of 162; 512 x 512: every 2.2
and 1.1 s.

With MOSS-Image (`moss::Dreamer` in `rt/moss.h`) the rows are the text encoder's own: Qwen3.5 9B's last layer's, before
its norm, which the 9B's last stage copies to the host for the followed sequence as the 35B's do its taps (`hmind` in
`rt/dense.h`). A picture's text is the empty prompt's three template rows, up to 72 of the sequence's last tokens'
rows, its seven after; the encoder's norm and MOSS's adapter make the prompt of them. With `dream_gain` each row goes
that many times as far from the mean of the picture's rows (the norm undoes a plain scale): more is crisper and more
about what is particular to the passage. Pictures of prose and code are mostly lettering here too (five of six test
passages with the 9B's rows), so each text row goes `dream_no_text` times a direction of lettering away from it, as
FLUX's (`rt/moss_letters.h`: the mean of the 9B's rows over FLUX's 80 prompts for pages, slides and signs less that over
its 80 for pictures of the same scenes, times 1.4). Of 18 test passages at the default 2.5, 14 come out without
lettering and still the passage's (a ferry and men with nets, a letter about a late part as a courier's van at a
warehouse, a review of a kettle as a kettle of tea, a theorem as mountains); both of code stay lettering and two keep a
heading over their picture. Above about 3.5 pictures drift to rooms and landscapes of their own and some lettering comes
back. With a distillation LoRA in force a picture takes its steps whatever `dream_steps` says (the Dashboard's Steps
shows them, locked), one pass each; without one a picture's last half of the steps is unguided (the same picture to the
eye, a fifth sooner), and it needs 8 steps or more. Alone, on a 3090, 384 x 384 in 4 steps with the turbo LoRA is a
picture every 0.8 s (8 steps without it 1.4 s); beside the 9B's reply on it at `image_share` 25 the first came 2.9 s
after the prompt and the next every 3.1 s, the reply a quarter slower (117 tokens a second, 155 without pictures; the
empty prompt is encoded once, first).

Another language model's rows go through a linear map onto the 9B's (`dream_map`, else `residual-view-<model>-moss.bin`
beside the image package): "MSV1", int32 K and D (4096), then f32 bias [D] and the 9B rows' mean [D], bf16 W [D][K]; a
row is `mean + dream_gain (W x + bias - mean)`. Each is ridge regression from the model's rows to the 9B's for the same
tokens, then each of the D outputs scaled to the spread of the 9B's (ridge shrinks it; a little less lettering). The
27B's (42 MB) and Flash Next's (105 MB) are fitted on 1.29 million tokens of 1,297 texts the models read, held out 70
others: the cosine after the norm is 0.82 and 0.76 (medians 0.84 and 0.80; the mean row's 0.34). The 35B's (84 MB), of
193,000 tokens of 240 passages of replies, 0.68 on 30 others. Mistral 5 Nano's (25 MB, not in the catalog), of the same
texts in its own chat template, each 9B row paired with its row that has read the same bytes, 0.65 (median 0.69). Of
pictures of six held-out passages, the 27B's come out as the 9B's own for five, Flash Next's for all six
(`misc/residual-view-moss-maps.png`).

The package is as the others (2.6): `manifest.txt` the transformer, `encoder.manifest.txt`, `vae.manifest.txt`, the
encoder's tokenizer and chat template. Its recipe has `image`, `encoder` and `vae` sources instead of `text`.

### 2.9 M5N forward pass (Mistral's `MistralLarge5ForCausalLM`)

Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview at 9cd610c3, which Mistral calls a preview): 40 blocks, width
3072, vocab 262144, native context 1048576, no positions in any layer. No GGUF of it exists that llama.cpp reads, so
`tool/m5n_pack.py` converts Mistral's consolidated checkpoint (its 72 sublayers become 40 blocks of a mixer and the FFN
after it, if any). Routed experts 27.6 GiB at Q2 (28 MoE blocks, 512 each): as GLM's, the hottest are resident and the
misses run on the CPU.

```
S_s = E[tok] for s in 0..2                                        the wide residual: 3 streams of 3072 a token
read(S; r, w)    = RMSNorm(sum_s sigmoid(r_s) S_s; w)              a sublayer's own constant gates, not a softmax
write(S, u; g, k): S_s = (1 - 0.1 sigmoid(-k_s)) S_s + 2 sigmoid(g_s) u      every stream, each with its own gate
for b in 0..39:   MIXERS MMM*MMM*MMMM*MMMM*MMMM*MMMM*MMMM*MMM*MMM     (M: GDP, *: MQA)
                  FFNS   --.EEE.EEEE.EEEE.EEEE.EEEE.EEEE.EEE.EE--     (-: dense, E: latent MoE, .: none)
  x = read(S; attn); xs = read(S; short)                         (E blocks: the same S, before the mixer writes)
  S = write(S, Mixer(x); attn)
  -: S = write(S, Dense(read(S; ffn)); ffn)
  E: S = write(S, Latent(xs) + Shared(read(S; ffn)); ffn)
logits = W_out read(S; output)

GDP(x):    q | k | v = SiLU(CausalConv4(W x)): 24 heads, q of 128, k 3 x 128, v 3 x 64 (a Householder step's k and v
           each); q and each k L2-normed; g = -exp(A_log) softplus(W_a x + dt_bias); β = σ(W_β x) (3 a head)
           per head, state M (64 x 128): M *= exp(g); for j in 0..2: M += β_j (v_j - M k_j) k_jᵀ; o = M q / √128
           out = W_o (RMSNorm_64(o ⊙ SiLU(W_gate x)) ⊙ o_norm)       the gate first, then RMS per head
MQA(x):    q = W_q x (16 heads of 256), k, v = W_k x, W_v x (one head each); scores q·k / 16, no sinks or positions
           keys: every position while the query sees at most 2048, else the 2048 its indexer scores best (ties: the lower)
           indexer: qi = W_iq LayerNorm(x) (4 heads of 128); ki = LayerNorm(W_ik x) (128, kept in the page)
                    w = W_iw x / √512; score_j = Σ_h w_h ReLU(qi_h · ki_j)
           out = W_o (softmax attention over the kept positions)
Dense(x):  W_down relu2(W_up x)                                     FF 12288: blocks 0, 1, 38 and 39
Latent(x): p = σ(W_r x); the 10 of 512 with the best p + bias, weights p_e / Σ p times 3.16
           z = W_ldown x (768); r = Σ_e w_e W2_e relu2(W1_e z)    experts 768 -> 4096 -> 768, no gate
           W_lup RMSNorm(r)                                         (the 3.16 cancels but against eps)
Shared(x): W_down relu2(W_up x)                                     one shared expert, FF 4096
relu2(h) = max(0, 16 tanh(h / 16))²
```

The residual is f32; Mistral's bf16 rounding points, FP8 KV cache and FP8 indexer are not emulated (nor by the reference,
`tool/m5n_ref.py`). Weights, every quant the same but the routed experts: Q8_0 matrices (those Mistral serves as MXFP8,
the attention's, the indexer's q, the dense FFNs' and the shared experts', first rounded to E4M3 times their block scale
as vLLM loads them; the rest, GDP's, the latent's projections, the indexer's key projection, the embedding and the head,
from bf16);
f32 the router and its bias, GDP's decay and beta projections, convolutions, A_log and dt_bias, the indexer's head
weights, the norms and the residual's gate logits. The routed experts: Q2_K (Q2) and Q3_K (Q3) quantized again from the
MXFP4 values by ggml, without an importance matrix; MXFP4 as published (Q4, lossless). Vision f16.

Sizes: dense weights 5.1 GiB (0.8 of it the embedding, in host memory); routed experts 27.6 GiB at Q2, 36.1 at Q3 and
44.6 at Q4 (1.97, 2.58 and 3.19 MiB an expert); GDP state 24 MiB a sequence in f32 (12 in bf16) and 6.2 MiB of
convolution tails, fixed; KV 10 KiB a token in f16. The Q2 on an RTX 4090 and an RTX 3090 holds all 14336 experts and
decodes one stream at about 135 tokens/s with drafts, 90 without.

State: a slot holds each GDP block's state (24 x 128 x 64) and convolution tails (the last 3 rows of q | k | v before
the convolution, f32) in QFN's buffers; a KV page holds each attention block's K, V and index keys of its 128 positions,
then the MTP layer's (no e4m3: `kv_format` e4m3 is f16 here). Any block may start a stage.

The pipeline is GLM's (`rt/m5n.h` follows `rt/glm.h`): stages by block range; a block's jobs: mixer (with the shortcut
read), route (the FFN's read, routing, the latent's input, the shared expert; a dense block's FFN), experts, combine
(the latent's norm and projection up, the write); waves, the tensor cores for the resident experts from 64 tokens a step
and the longer steps where the GPUs hold the whole model as GLM's (2.5). Unlike GLM's: a read or a write is one kernel
with constant gates, nothing a token computes (`m5n_read`, `m5n_write`); a MoE block reads the residual twice before its
mixer, so the router and routed experts take the block's input, beside the mixer, and only the shared expert its output;
a block without an FFN is a mixer job alone; the CPU legs move the 768-wide latent, not the width (`zl` out, the misses'
weighted sum back into mapped memory, which `m5n_latent_norm` adds to the resident experts' before the norm); expert
bundles are `[up | down]`; and the indexer scores single positions, not pools.

Drafts: the package's MTP layer (`mtp.manifest.txt`, `mistral5n.mtp.depth` 3; `Model::mtp_layer`), one block of a single
stream on the last GPU, all of it resident there (`TensorCache::nextn` is `mtp.`: its 512 experts, MXFP4 in every quant,
1.7 GiB, go with the dense weights):

```
h = read(S; output) of the row (the head's input), e = E[next]
x = W_eh [RMSNorm(e; enorm) | RMSNorm(h; hnorm)]
a = MQA(RMSNorm(x; attn))                                  its own K, V and index keys in the pages, its own indexer
u = Latent(RMSNorm(x; short)) + Shared(RMSNorm(x + a; ffn))
out = RMSNorm(x + a + u; norm); draft = argmax W_out out   the model's head, the whole vocabulary
```

The MTP pass (3.4) appends the K, V and index keys of every row of the step whose next token is known and runs the rest
on the draft rows; each level of the chain (`mtp_depth`, 3 by default) runs the block again a position on, on a draft
row's `out` as h and its draft's embedding, while the draft head is at least `mtp_min_p` sure; those embeddings are
token_embd's Q8_0 rows, which the GPU reads from a pinned copy in mapped host memory (0.8 GiB of RAM). Drafting slots
keep a second state buffer and chain slots `mtp_depth` + 1, as QFN's (section 5); it drafts while at most 2 streams run, the
chain in the first 2 slots (the auto `mtp_streams` and `mtp_chain_streams`). There is no DFlash2 drafter, and copied
drafts are QFN's. The Q2 on an RTX 4090 and an RTX 3090 (`bench --gen 256 --preload wait` over the short goldens, greedy,
`split 23`), tok/s in all: one stream 92 without drafts, 124 - 126 with one a step (73% of drafts kept), 134 - 137 with
the chain (66%); two streams 175, 175 and 188; at 3 and 4 streams drafts cost more than they bring (221 against 237 and
282 - 294 against 305), so they stop at 2. On one RTX 3090, where about half the experts stay on the CPU (`bench --gen
256 --slots 32 --preload wait`, the chain forced at every load), one stream gains less: Q2 85 against 80, Q4 78 against 68;
two streams 93 against 89 and 81 against 81; from 4 streams it loses (Q2 122 against 148, 239 against 446 at 32): a
verified step's drafts route to experts the GPU does not hold. Where the experts do not all fit, the layer's 1.7 GiB costs
resident experts at every load (10 - 22% of the tokens/s from 4 streams on one 3090, not drafting), and where the whole
model just fits, slots and context (6.1). So the model's default is `mtp 0` (its header's `defaults`): no
drafts until the setting turns them on.

Vision (`rt/m5n_vision.h`, Mistral's Pixtral-style ViT): 30 blocks of 2048 over 14 x 14 patches (RMSNorm, 16 heads of 128
with a 2-D rotary embedding, SwiGLU 6144; f16 weights and activations), an RMSNorm, a 2 x 2 merge and a GELU MLP to
3072; an image's tokens are `([IMG] x w [IMG_BREAK]) x h`, the last break `[IMG_END]`, every row of the block the
encoder's (section 9). Against `tool/m5n_vis_ref.py`'s f32 reference its rows are within 0.4 - 0.9% (relative error) from
28 x 28 to 336 x 224 and 2.5% at 1540 x 868; 336 x 224 encodes in 16 ms.

Goldens against `tool/m5n_ref.py` (section 11), Q2: 97.9% of the short prompts' tokens with `--mode test`, 98.3% with
`--incr 1`, 97.1% with `--batch 5`; long prompts (2.3K - 3.9K tokens) 96.4% with `--incr 1` and with `--batch 4`. The
misses are near-ties (gaps of 0.1 or less).

## 3. Jobs and steps

### 3.1 Records (`rt/core.h`)

- `Job`: kind, layer, wave, lane, stream (GPU: 0 compute, 1 h2d, 2 d2h). `wait` counts unsatisfied edges; `deps`,
  `on_launch`, `on_done` hold the edges. A GPU job's `gpu(job, stream)` enqueues work; a CPU job's `cpu(job, item)`
  runs one of `items` work items, and `prep(job)` runs once on release (it may set `items` from data, e.g. the
  routing). Workers take items from an atomic counter; whoever finishes the last completes the job.
- `Step`: its jobs and a count of those not done; `past0` when it has left stage 0.
- `edge(a, b)`: same GPU lane: a *launch* edge (stream order, or `cudaStreamWaitEvent` across that GPU's streams;
  nothing waits on the host). Anything else: a *completion* edge, released by whichever thread sees `a` finish.
- A sequence is in at most one step in flight, so there are no edges between steps.
- Jobs may append jobs to their running step (CPU expert down jobs, upload batches) as long as they add them to
  `Step::left` before releasing them.

### 3.2 Job kinds

| kind | lane | work |
|---|---|---|
| embed | IO | token rows dequantized into pinned residual rows (images: their embeddings), copied to stage 0 |
| ngram | IO | QFN's n-gram rows through the row cache, copied to the n-gram layer's stage |
| engram | GPU | the n-gram branch into `R` |
| gdn / qsa | GPU | a layer's GR read, mixer, GR write (the attention layers' kind is `qsa` for QFN, `attention` for DeepSeek and the dense models and every mixer of GLM and M5N, and `layer` for Inkling, whose job is a layer visit, or a stage's visits in one graph: `aux` one past its last layer) |
| route | GPU | the FFN's GR read, router top-10, the resident experts' plan, the shared expert; in short steps with a CPU leg, the routing and the input rows into mapped staging |
| experts | GPU, CPU | grouped GEMVs over resident (or uploaded) experts; CPU experts for misses |
| combine | GPU, CPU | CPU: the misses' weighted sum into mapped host memory; GPU: FFN sum into `R` (GR write) |
| head | GPU, CPU, IO | GR read + lm head, MTP pass; CPU sampling; IO the MTP inputs' embeddings |
| copy | GPU streams, IO | metadata, stage boundaries, routing, logits, MTP rows; IO: promotions' bundles through DRAM |
| load | IO, GPU | weight loading, expert transfers, reads from the files, slot resets |
| vision | GPU | one image through the encoder: a step of its own |
| image text, denoise, image decode | GPU, IO | an image model's pieces (2.8) |

### 3.3 One QFN layer (`Pipe::plan` in `rt/qfn.h`)

```
GPU compute                     GPU copy                          CPU pool
mixer L
route L ───────── launch ─────► d2h routing + xf ─── done ──────► routing(): count, misses by domain
experts L (resident)                                              per domain: gate/up of DRAM hits at once, of
                                                                  misses as IO reads them; down, column sums
combine L ◄─────────────── completion edge ─────────────────────  into hyr (mapped)
mixer L+1 ...
```

- No misses (every expert resident in that layer): no CPU leg at all. Otherwise the combine waits on the CPU sum
  (a completion edge; with no actual misses that step it completes as soon as the routing lands).
- Steps of up to `HOST_T` (16) tokens have no d2h copy: the route graph's routing branch ends with a kernel that writes
  the routing and `xf` into the mapped staging, and the CPU leg starts when the route job's event completes. Every
  layer's route graph does it where any expert is on the CPU, so one graph a shape serves whatever the residency.
- A domain's experts in its DRAM cache start as soon as the routing lands, each missed one when its read is done,
  so the reads overlap the CPU's work (GLM, DeepSeek and M5N the same).
- CPU experts are dealt to domains by `expert % domains`, largest first. With enough experts each work item runs a
  whole expert; with few, an expert's gate / up rows are split in `C` chunks and its down rows in `Cd`, as many as
  finish soonest over the workers (whole tiles of the CPU GEMM: 16 rows, 32 with AVX-512), and the last down chunk
  touching a sum column reduces it (`reduce_ready`). The sum order is always by expert number (deterministic rounding).
- Upload policies (`upload_experts`): a per-layer `ExpertCache::Gate` serializes slot ownership; routing selects
  LRU victims (`choose`), IO reads the incoming bundles (`fetch`) while d2h copies victims out (`retain`), then the
  new experts run on the GPU and add into `yg`. Experts with fewer than `min_rows` routed rows stay on the CPU.
- At up to 4 tokens the combine follows resident/uploaded experts in stream order instead of a completion barrier.
- Graph keys: `layer * 8 + job` (0 mixer, 1 route, 2 experts, 3 combine, 4 n-gram, 5 uploads), head `NL * 8`,
  MTP `65536 + drafts`.

### 3.4 The whole step

- Per stage: the metadata copy (and fresh slots' state reset) ahead of its first compute job.
- Stage boundary: residual d2h into the next stage's pinned `hR`, then h2d. Leaving stage 0 sets `past0` and wakes
  the conductor (it may start another wave there).
- End: head over the logit rows, logits d2h (f32), sampling on the CPU (one item per sampled segment), then the
  MTP pass when drafting: the CPU lays out every row whose next token is now known with that token's embedding, the
  GPU runs the MTP layer (and the draft head on draft rows), drafts go back to their segments. Prompt-only steps
  still run MTP up to its KV append so its cache stays whole.
- Candidates (QFN, the dense models, `sample_candidates`): when every sampled row of a step draws from its best 256 logits with nothing
  adjusting them (greedy, or top-k 1-256 without penalties or bias), the head picks each row's candidates on the GPU
  (a two-pass radix select over the top 22 bits of order-preserving keys, `op_sample_cand`: a superset of the best
  256) and only those cross instead of the rows; the CPU sorts them by value then id as the full-row sampler orders
  them, so the samples are the same. A row with more than 2048 candidates (near ties) reads its whole row.
- `Meta` (`rt/ops.h`): per token position, slot, segment and rotary triple; per segment first row, length, slot,
  state buffer, checkpoint token, page-table offset; the packed page tables. Kernels that mix positions read it, so a
  CUDA graph built once serves every later step of the same token count.

## 4. Lanes (`rt/lanes.h`)

- **GPU lane**: one thread per GPU. Streams: compute (the thread's per-thread default stream, where fbcu launches),
  h2d, d2h. Launches every ready job, oldest step first, except that while some stream decodes at most
  `prefill_kernels` compute jobs of prompt work (steps with prompt tokens) are in flight, so a decoding step's kernel
  waits behind that many of a prompt's kernels rather than its queued layers. With `drafts_first` (auto: GLM) the last GPU
  starts no later step's layers between a step's head and its DFlash2 pass, while the step samples: queued there they would
  all run before the pass, and the wave's next step, which needs its drafts, would leave the first GPU idle. An image model's
  pieces are not in that order: one goes first when it is due, else not at all (2.8). Every job records an end event;
  polls them for completion; yields for `poll_spin_us` with nothing done, then naps up to `poll_max_us`. Event times
  are mapped to the host clock through a reference event. A GeForce card under WDDM has one copy engine for both
  directions, so an upload can wait behind downloads queued before it (the last GPU's logits, for one), and the driver
  holds an upload launched behind many kernels until few of them are left (a handoff to a GPU still busy with the step
  before: up to 30 ms, done a few ms before its first layer needs it).
- **CPU pool**: `workers` threads (0: one per physical core, pinned to its last hyperthread; -1: half; `worker_affinity
  none`: every logical CPU, unpinned). Queue 0 is shared (routing, sampling, dense glue); queue 1 + d is CPU domain
  d's experts (`cpu_domains`: NUMA node, L3 cache, or one). A worker serves its domain's queue and the shared one,
  and steals from other domains when both are empty. Each queue has two classes: prompt work (jobs of steps with
  prompt tokens) runs only when no other work is ready, and while some stream decodes only on the last
  `prefill_workers` workers (0: all). Workers take a job's items one at a time, so a decoding step's job waits for
  the next free worker rather than for a prompt layer's hundreds of CPU experts.
- **IO lane**: `io_workers` threads (0: as many as CPU workers): weight loads, embeddings, n-gram rows, expert
  bundle reads and upload/eviction copies. `direct_io` bypasses the OS file cache.
- **KV snapshot thread** (`rt/kvstore.h`): device copies on its own streams, disk IO.

## 5. Conductor (`rt/main.cpp`)

```
loop:
  housekeeping: save routing counts (30 s), sweep old snapshots (1 h), publish graph memory changes (1 s)
  apply settings from the front end (live: now; drain: flag a reconfiguration; restart: record for the UI)
  take new requests (refusing over-context prompts and bad images; queue image encodes), apply cancels
  finished copies: parked streams to the back of the queue, restores done, held slots released
  admit from the queue head while a slot and its pages are free (resume from a snapshot when one matches)
  nothing in flight: reconfigure (drain settings)
  CPU-policy expert promotions: a plan when none is in flight and every running step began after the last one ended
  the image model's next step when its last one is done (2.8)
  each idle wave, longest idle first, while stage 0 has room (stage0_waves): end cancelled / full sequences,
      grow or park at page boundaries, rebalance (decoders off prompt waves), build() and launch() its step
  each still idle wave no other sequence calls home, while stage 0 has room: a prompt's next chunk chained to its last one
  wait up to 2 ms for finished steps: commit tokens, reply, take snapshots
```

- `build(w)`: one decode token per decoding sequence of wave w ([next, draft, ..] when it may draft), then prompt chunks
  up to 256 tokens in all (GLM, M5N: `step_tokens`), at most `prefill_budget` beside decode tokens, at most 64 logit rows /
  segments (GLM's and M5N's longer steps: 128). A chunk ends at the next cache point. Only positions its KV pages hold. A sequence in a step in flight is skipped.
- Chained chunks (`prefill_overlap`, default 3 in flight per prompt, 1: off): while a prompt chunk runs, the prompt's
  next one starts on an idle wave that no other sequence calls home (its own it takes), so one chunk's GPU work overlaps
  another's CPU experts and the GPUs pipeline a single prompt: with two waves on two GPUs they alternate, and the second
  GPU goes from one chunk to the next. The waves share the slot state, so the later step's slot-state work waits for
  the earlier one's per layer (its mixer; the n-gram conv; the MTP pass), through a `Chain` the earlier step signals,
  and its last job for the conductor to have committed the earlier step's tokens (sampling and `toks` see them in
  order). Positions count the tokens in flight (`ahead`); a segment carries the two tokens before it for the n-gram
  rows. No chunk follows one that ends at a cache point (its snapshot sees the state of exactly those tokens).
  Output is bit-identical with and without. It shortens a long prompt's time to first token when the CPU workers
  have slack (a warm expert cache); a cold cache saturates the CPU and gains nothing.
- Prompt waves (QFN): a wave homing a sequence with prompt tokens left, or running a chained chunk, hands its decoding
  sequences to the other waves when it is idle and takes none, while some wave has no prompt (otherwise the waves
  share evenly). A prompt chunk's step then carries no decode tokens that would wait for its CPU experts for the
  whole step, and gets all 256 tokens. With the CPU pool's classes this keeps a long prompt from setting the pace of
  every stream.
- Waves (`waves`, 0: two per GPU for QFN with CPU experts, about four in all for DSF, GLM and M5N, one per GPU for dense
  models or when every expert fits):
  each has fixed per-stage workspaces sized for 256 tokens (GLM, M5N: `step_tokens`), so the count is fixed at startup. The streams are spread
  evenly over them. More waves than needed only add weight reads; a count that is not a multiple of the GPUs convoys.
- Waves in use (QFN with `waves` 0): while the CPU has little to do for them, the decoding sequences share one wave per GPU
  (a step reads each weight once for all of them) and the other waves are for prompts; where CPU experts leave gaps, every
  wave decodes. The measure is how many of a decoding sequence's routings a layer and step the CPU computed (the mean of
  the latest decode steps, `Step::cpu_rows`), times the decoding sequences, over the GPUs: below 3 they share, from 3.6 on
  they spread again. It follows the expert cache as it warms up, the text and the number of streams. While they share and no
  prompt runs, stage 0 takes one wave at a time.
- Admission is FIFO: new requests, parked streams and (after a reconfiguration) sequences beyond the new memory
  share one queue; nobody passes the head. A joining sequence takes the lowest free slot (the drafting ones) and
  pages for its tokens plus one.
- **Timeslicing**: a sequence that fills its last page is at a boundary. With a free page and nobody waiting it
  takes one more; otherwise it is parked (slot state and pages copied to a host blob, slot and pages freed) and
  waits at the back of the queue.
- **MTP**: drafts only while at most `mtp_streams` sequences are active (0, auto: 8; a dense model and Inkling 64, every load; GLM 1;
  M5N 2). A sequence that skips an MTP pass never drafts again (its MTP KV is incomplete). QFN's and M5N's drafting
  slots (the first `mtp_streams`) keep two recurrent-state buffers, the first `mtp_chain_streams` of them (chain
  slots) the larger of `mtp_depth` and `copy_drafts` (QFN) + 1: the kernels also write the state after each drafted step's tokens but its last to the next
  buffers in turn, and a step that keeps acc of its n tokens continues from buffer (sbuf + acc) % that count, so a rejected draft falls back to the state before it. Sampling each
  row normally and keeping its draft only if it comes out is exact for any sampling.
- **Undo log** (the dense models, `UndoLog` in `rt/ops.h`): a slot has one state buffer whatever it drafts. A step with
  drafts leaves in it the state after the segment's first token, and writes what each draft's row feeds the recurrence
  (its q | k | v before and after the convolution, its gates) to the slot's log, `mtp_depth` rows a GDN layer. The slot's
  next step first runs the rows that stood (`Seq::sbuf` of them) into the state, then its own. For the 27B a row of every
  layer is 3.8 MiB, where a state buffer is 77.6. A copy of the state (a snapshot, parking) runs them first (`settle`).
- **DSpark** (DSF; Inkling's and QFN's DFlash2 the same way, and copied drafts, section 2.1): every slot may draft
  (DFlash2: the drafting slots), and the drafter's window latents (DFlash2: its context) run in every step, so a
  sequence never loses drafting. Its drafts come with their chances to stand (the confidence head's products;
  Inkling's, DFlash2's and copied drafts' calibrated; below `mtp_min_p` none is made). DFlash2 and copied drafts verify
  no more drafts than a slot's state buffers hold. A wave's step verifies
  them in order of that chance across its sequences, each while it raises the expected tokens a second of a step that costs a + b rows: with t tokens expected and r rows so far, a draft of chance
  p joins while p (a + b r) > b t. a and b are a least-squares fit of decode steps' latency (plan to finish) over the
  last hundred or so, a step counting three times the fit's prediction at most (one held up by something else moves it
  little); until the rows have varied, b is a fifth of a row's share, so drafts get tried and measured.
  Cheap rows (latency-bound steps) verify long blocks, dear ones (CPU experts reading DRAM) short or none. The draft
  A dense model's steps do not cost a + b rows (its GEMMs change kernels at 5 and 33 rows), so its planner uses the measured
  time of each row count instead (`RowCost`: a running mean, between two counts their line): with the sequences' drafts in
  order of chance it takes the number with the most expected tokens a second. The draft
  pass itself costs d (its time is measured and kept out of the fit): a wave of n decoding sequences runs it while
  n (1 + g) / (a + b n (1 + k) + d) > n / (a + b n), with g the chance-weighted drafts a step verifies per sequence
  (what it expects to keep) and k their number, averaged; when it does not pay, one pass in 64 refreshes g and k.
- **MTP chain** (`mtp_depth` > 1: the 27B's default, 3, M5N's, 3, in its first 2 slots, and that of a QFN package whose
  manifest has `hp flashbang.mtp_depth` (the 35B's with Qwen's MTP layer of December 7, 3) while one stream runs, from
  14000 MiB of VRAM on; else opt-in): the MTP pass runs the layer again on its own draft rows' output (QFN's residual; a
  dense model's after the head's norm, which is what vLLM's qwen3_5_mtp feeds back; M5N's after its own) and their
  drafts' embeddings (the draft vocabulary's rows of `token_embd` in bf16: QFN's on the last GPU, a dense model's in
  pinned host memory, which the GPU reads a 10 KB row a draft from; M5N's whole Q8_0 table in mapped host memory), one
  position further each time, up to `mtp_depth` drafts; each draft after the first
  runs only while the draft head's probability is at least `mtp_min_p`. A level whose position its sequence's pages (or
  the step's attention) do not reach runs at position 0 of a trash page of the MTP KV cache and its draft is dropped.
  Not with presence or frequency penalties or a reasoning budget that may force a token. QFN's is faster for one stream
  and slower under load (TUNING.md 2.1). A step verifies the drafts after the first only in a chain slot (a dense model:
  any drafting slot) while at most `mtp_chain_streams` streams run, and a step with more draft rows than that runs the
  first level alone. New sequences take the lowest free slot, so the chain slots go first.
- **Lighter MTP** (QFN, opt-in, output unchanged: drafts are verified): `mtp_q8` uses Q8_0 copies of Flash Next's MTP
  layer's bf16 matrices (not the K = 320 hyper-connection ones), `mtp_head_q4` a Q4_0 copy of the draft head, both
  made at load from the package. The draft argmax over the vocabulary runs in many blocks a row (`ARGMAX_SCRATCH`).

Modes: `serve` (front end), `test` (goldens), `bench` (no front end), `kbench` (one GPU op at a time), `vision` (an
image's embeddings), `image` (the image model's picture of a request in a file), `models` (the model list). test,
bench and kbench exit through `std::_Exit`: lane threads are never joined.

## 6. Memory

### 6.1 Spaces (`rt/mem.h`)

Fixed-capacity bump arenas with a label per allocation, reported to the UI. Per GPU: VRAM (dense weights, the waves'
workspaces), experts (slabs and slot maps), state (slots and KV pages), and an accounting-only graphs/driver space
(observed growth during graph preparation), and on one GPU each the vision encoder and the image model (2.8). Host:
the image model's LoRAs (pinned, allocated again for each set), pinned staging (mapped: the GPU combine reads the CPU
sum in place, and short steps' routing is written there in place), the load ring (released after loading), promotion
staging, snapshot staging, per-wave upload buffers, and the full expert preload (pageable, one block per layer).

The GPUs (`gpus`, by number in nvidia-smi's order) are chosen before CUDA starts, which then sees only those, the
`head_gpu` last: without a list every one from compute capability 8.6 on with at least a third of the largest one's
memory, read through NVML (`rt/gpus.h`); a `CUDA_VISIBLE_DEVICES` in the environment is the list the numbers count in.
The engine's devices are in that order, the pipeline's; settings, logs, lane names and the UI have the GPUs' numbers
(`gpu_no`, `rt/core.h`), and the timeline's rows stay in the pipeline's order.

Sizing at startup: free VRAM per GPU, less `reserve_mib`, capped by `vram_limit_mib` and `expert_mib`; dense weights,
workspaces and state first; the expert cache gets the rest. `reserve_mib` is by default what the CUDA graphs of the
GPU's layers may take (`waves` x (32 + 0.36 x `graphs` x layers) MiB; QFN, whose graphs have branches, 0.5 and for an
MTP chain on the last GPU `waves` x (40 + 12 x `mtp_depth` x (`mtp_chain_streams` - 1)), the streams up to 8; they
grew by at most 88% of it) and 128 MiB, or 2048 where a display is attached: 1 GiB for the driver and the kernels, and
1 GiB that stays free for other programs (TUNING.md 3.3); 1024 where the whole model fits, which leaves room to spare.
With an image model on one of the language model's GPUs a set `reserve_mib` is raised to that where it is less: one
chosen while the model left room to spare is too small once the image model fills the GPU. What is left to auto of
`context`, `slots` and `kv_pages` follows from whether the whole model fits (`size_state` in `rt/main.cpp`), always
with 1 GiB to spare on every GPU:

- **It fits** (a dense model and Inkling must): the longest context of 256K, 192K, 128K, 96K, 64K, 48K and 32K tokens
  (at most the native one) whose pages fit beside 4 slots, 8 from 96K and 16 from 192K; then up to 64 slots while each
  has 4096 tokens of pages; then pages in the rest, up to 8192 or a full context a slot. One wave per GPU (on
  several). A dense model or Inkling that leaves less takes 2 slots and the longest context down to 4K tokens that
  fits, or says how much is missing and exits.
- **Some experts stay on the CPU**: every page costs resident experts, so the longest context whose pages take a tenth
  of the VRAM, 32K at least; slots in about 1/8 of the smallest GPU (at most 32); pages in that tenth, up to 32 a slot,
  12 a slot at least, counting the slots `slots` sets where it does. A GPU without room for that halves the context and
  the slots, down to 4K tokens.

An automatic split that leaves a GPU short of what its layers need moves stage boundaries while that makes the model
fit. A reconfiguration (6.4) sizes slots and pages again, for the context of the start.

Under WDDM a process's free VRAM is its video
memory budget less its usage: Windows keeps part of each GPU (about 1 GiB on a 24 GiB card) out of the budget, and
the Memory page shows the unused memory past the budget as OS. `rt/heap.h` replaces global `new`/`delete` and
counts every C++ allocation by scoped tag (`heap::Scope`) for the Memory page; it does not see CUDA, CRT internals
or the front end.

### 6.2 Dense weights (`rt/tcache.h`)

Placed on the GPU of their layer (the head on the last), loaded by IO jobs through a pinned ring, verified against
the file (head and tail of each tensor). `token_embd` stays in host memory: the CPU embeds. A QFN model's nextn MTP
layer (the 35B's blk.40) goes on the last GPU with its experts while it drafts (`TensorCache::nextn`).

### 6.3 Expert cache (`rt/experts.h`, QFN)

- **Residency**: after the split is fixed, each GPU's expert capacity is filled greedily with the hottest experts of
  its layers, from routing counts saved in `expert-stats.bin` (Flash Next's; another model's `expert-stats-<id>.bin`)
  next to the model, or `stats`; an installed app copies the ones it ships (`installer/`: Flash Next's, the 35B's,
  DSF's, GLM's and M5N's) there before the model first loads. Without any, a GPU's layers get the same number of slots each, for
  their lowest-numbered experts. Per layer a slab of fixed-size slots (one format per layer), `slot[expert]` and its
  device copy `dslot`.
- **cpu policy** (default): misses compute on the CPU. Residency follows a score per (layer, expert): the CPU time a
  resident copy saves, one read of its weights in every step that uses it plus 0.45 of that per routed row (a
  prefill miss of about 9 rows costs about 5 reads, a decode miss 1.5), fading with a half-life of 32 decode steps'
  time (a step of T tokens counts 1 + T / 32, so a long prompt fades as fast as it ran). The scores start from the
  saved statistics and order every fill, so a reconfiguration keeps what was learned. Promotions (`promote`) run
  alongside the steps: each layer has 8 spare slots, and per spare the j-th best non-resident expert replaces the
  j-th worst resident one when their scores differ by more than 1.5 times their noise (the root of their sum), the
  largest margins first. Bundles go through a 32-bundle pinned ring to the h2d stream, then a patch of `dslot` on the
  layer's compute stream switches them in (earlier steps keep the old map, later ones the new). Freed slots are
  spares again after the plan, reused once the steps that may still read them are done (the conductor's fence).
  The constants come from replaying routing dumps (`FB_ROUTES=<file>` writes one) of stories, code, reasoning, chat,
  other languages and agent prompts: half-lives from 32 to 128 do about equally well, the noise multiple trades
  adaptation (1) against churn under load (2), and the swaps per layer and plan are the lever for prefill. No single
  static set serves all of these loads as well as adapting does, so a cold start is short-lived.
- **Tail skip** (`tail_skip`, off by default; cpu policy; after Strata's): in a step without prompt tokens a miss is
  neither read nor computed where no token of the step has it above the lightest three tenths of its experts (3 of
  QFN's and M5N's 10, 2 of the 35B's and GLM's 8 and of DSF's 6). By rank, not by a threshold of the weights, and the other
  experts' weights stay as they are, so a token's sum only lacks those. Resident experts always run. It changes the
  output. DeepSeek Q3 on two L40S, as it runs by default (writing tasks, greedy, 384 tokens): one stream decoded at 19.2
  tok/s instead of 15.2, four at 49.3 in all instead of 37.3. With the same experts in VRAM either way (`--mode bench --gen
  256 --mtp 0 --promote 0`): Flash Next Q3 on one 3090 24.5 tok/s instead of 15.9, 16 streams 98 in all instead of 77; the 35B
  Q4 with 4000 MiB of experts on each of two L40S 45.7 instead of 29.9, four streams 33 in all either way. Greedy tokens that
  were still the first choice (`--mode test --incr 1`), with it and without: DeepSeek Q3 95.9 and 97.7% of 512, the 35B 91.7 and
  93.6% of 1536, GLM Q2 84.8 and 86.3% of 512, Flash Next Q3 95.0 and 99.0% of 200.
- **upload / hybrid**: misses are uploaded on demand into LRU slots (hybrid: only for steps with a prompt segment of
  at least `expert_upload_min` tokens). `expert_upload_rows` / `expert_prefill_rows` leave thin misses on the CPU.
  `expert_host_copies` keeps uploaded bundles in DRAM so evictions need no d2h copy. Promotions are off.
- **DRAM caches**: per CPU domain a cache of bundles `[gate | up | down]` (M5N's, without a gate, `[up | down]`;
  `expert_dram_mib` split evenly; -1, the
  default: every CPU expert as far as the RAM available at the start allows beside the n-gram and snapshot caches and
  a reserve of an eighth of RAM, at least 16 GiB or a quarter of a smaller RAM; an auto snapshot cache makes way for
  it, down to 1 GiB, since a snapshot it drops is still on disk), filled by IO reads (`fio::BlobLru`).
  `preload` fills them at startup with the hottest non-resident experts, on their domain's CPUs (first touch); in the
  background its reads wait while a step's are in flight (`reading`), so a prompt that comes meanwhile has the drive.
  `expert_preload_all` instead loads every bundle into one immutable store (no cache), on as many threads as IO workers. Under the cpu policy:
  - A miss of a step with prompt tokens evicts the lowest DRAM score (`drec`: the residency score with each step's
    units divided by its 1 + T / 32, so what a copy saves per unit of time), in order from a scan's 32 lowest. A
    prompt chunk uses nearly every expert of a layer, so an LRU cycles through them all; this way a prompt's experts
    make way for each other, and a decode's stay. Every other insertion evicts the least recent: decode misses less
    with recency than with scores.
  - A promotion takes its hot expert out of DRAM (it moves to the GPU; a `copy` in the timeline, a `load` only when
    DRAM lacks it and it is read from the files, which bench counts) and copies its cold one back from its slot:
    d2h into an 8-bundle pinned ring, paced by the hot reads, then an IO worker. Most of those are hit on the CPU
    later; without it a demoted expert is a file read away even when the cache could hold every CPU expert.
  - Up to 16 evicted bundles nobody holds are reused by the next loads of their size: fresh pages cost about as much
    as the read itself.
  - `xreads` in the stats counts the bundles read from the file (TUNING.md 2.1).

### 6.4 Sequence state

- **Slots** (`slots`, 0: auto, 6.1): per stage the GDN states (GLM's KDA, M5N's GDP) and conv tails of its layers, the n-gram history (QFN). A dense
  model has one buffer a slot, and an undo log (section 5) for each that may draft. QFN's slot s's first buffer: `s < nc ? nb s : s < n2 ? 2 s + nc (nb - 2) : s + n2 + nc (nb - 2)` (ops.h `sbuf_first`;
  n2 drafting slots, the first nc of them chain slots with nb = max(`mtp_depth`, `copy_drafts`) + 1, the rest 2).
  With DFlash2 the last stage also keeps each drafting slot's context ring (bf16; the 35B's 11.25 MiB, Flash Next's and the 27B's 45).
- **KV pages** (`kv_pages`, 0: auto, 6.1; at least one full `context` whatever it says): 128 tokens, the same page
  numbers on every stage; a page holds that stage's attention layers' K/V rows, the MTP layer's rows, and QFN's
  indexer keys (`IPAGE` floats a layer). A sequence's page table travels in `Meta`. A free page that held tokens keeps
  its page key (section 7) in an LRU: a copy into VRAM (a restore, an unpark) takes back the pages that still hold its
  tokens instead of copying them, and other uses take such pages only when no empty one is left, the longest free
  first (a sequence's last pages before its first ones, which more prompts share). The empty pages are a stack, sorted
  whenever every page is free so they are handed out from 0 again (the UI's page table stays tidy).
- Formats: `state_format` (bf16 default; f32, f16), `kv_format` (f16 default; f32, bf16, e4m3; DeepSeek's, Inkling's,
  GLM's and M5N's kernels have no e4m3, so it is f16 for them).
- Context: `context` up to 1048576 (`KPS` pages; 0: auto, 6.1). `yarn_factor` / `yarn_original` apply static YaRN to
  every rotation (attention, MTP, indexer).
- **Reconfiguration** (drain settings): with nothing in flight, graphs are destroyed, state and expert spaces are
  reallocated, residency refilled and uploaded, graphs prepared again, and running sequences prefilled again from
  their tokens. Dense models record drain settings as restart-only.

### 6.5 Safety rules

1. A step's workspaces are its wave's; a wave runs one step at a time.
2. The state a step touches belongs to its sequences, each in at most one step.
3. A job starts only when its inputs are complete, or ordered before it on the same GPU.
4. Slot ownership spans GPU completion: upload policies hold the layer's gate; promotions write only a spare slot and
   reuse a freed one after every step that began before its patch; reconfigurations run with nothing in flight.
5. A copy holds its sequence (or a finished one's slot and pages) until it is done.

## 7. KV snapshots (`rt/kvstore.h`)

A hybrid model's recurrent state exists only at positions it ran, so prefix reuse needs whole-state snapshots at token
boundaries. Taken at the front end's cache points (a prompt chunk ends there), at the end of a stream and at the end
of a prompt (streams of at least `kv_min_tokens`; not a prompt's end 16 tokens or less after a cache point, as a
chat's generation prompt is). A full KV page is a function of the tokens up to its end, so it is stored once, keyed by
their hash (its page key, which also says whether its MTP rows are whole), and shared by every snapshot that starts
with those tokens. Keys are 128 bits, two independent hashes of the tokens (FNV-1a and a multiply-xorshift). A file's
name says what it holds, `<fingerprint>-<key>.kvp` for a page and `<fingerprint>-<key>-<tokens>[m].kv` for a record
(m: its MTP rows are whole), so a start lists the folder and opens nothing: the first open of a new file took 6 ms on
the development PC (later ones 0.04 ms), a minute for 10,000 files. Its header holds the same, which a load checks. The
folder may hold other files: only files with such a name, or with that header under an older version's, are ever
deleted. A snapshot's record holds its tokens, the slot's state (GDN states, conv
tails, n-gram history, DFlash2's ring) and its last, partial page; a page holds every attention layer's K/V rows, the
MTP layer's and QFN's indexer page; both in layer order (restores under any split). A save copies only the pages not
stored yet and a restore only those not still in VRAM (section 6.4), so a tool loop's turn moves the slot state (59
MiB for QFN) and its new pages, not the whole context's KV. Records and pages share a DRAM LRU (`kv_dram_mib`; auto
gives way to an auto expert DRAM cache, section 6.3) in front of a file each (`kv_dir`, by default `flashbang-kv` in the
temporary folder; aged out by `kv_disk_days`, `kv_disk_gib`, after a save but at most once a minute; a save touches the
page files it refers to, at most hourly). One worker does the copies and, while no copy waits, the file writes. A request resumes from the longest snapshot that is a proper prefix of its prompt.
`kv_fp` (model, formats, MTP, YaRN, layout) is hashed into every key: change it whenever what a page or snapshot holds
changes. In keys an image's pad tokens stand for a hash of its pixels, and no snapshot ends inside an image. Parking
uses the same copy path into a host blob that is not indexed; an unpark also takes back the pages that still hold its
tokens.

## 8. Kernels

- `rt/ops.cu`: norms, float-weight GEMV / tensor-core GEMM (GR, router, n-gram), GR read/inject/write, causal conv,
  GDN delta rule (per segment, the state in registers), RoPE, KV append, paged attention, QSA indexer, routing (fused
  top-k + plan at <= 4 tokens), SwiGLU, expert gather/combine, the abliteration's edits (2.7), n-gram gate and conv, argmax, the vision encoder's f16
  tensor-core GEMM and flash attention.
  Attention (`op_attn`, QFN and the dense models, every step size) works in tiles of up to 128 rows: up to 32 consecutive
  queries of a segment times the q heads that share a KV head (the 35B 16 x 8, Flash Next 10 x 12, the 27B 21 x 6), so a
  key is read once for all of them. q.K and P V run on the tensor cores with 16-bit operands under an online softmax, the
  next 32 keys loading meanwhile; e4m3 rows become halves by moving bits. A tile's keys are split into parts and
  `k_attn_merge` joins their partial results: 32 parts in steps of up to 16 tokens, so a sequence's sums do not depend on
  the step's other rows, a thread block taking several where there are many rows; in larger steps as many as fill the GPU
  best, a block each. With QSA a tile reads every block one of its queries keeps
  (`k_attn_sets`: neighbours keep mostly the same ones), each query masked to its own.
  QSA's scores: a block a key range and, above 16 tokens a step, up to 32 queries; then an exact radix selection of the
  512 best (`k_idx_top`), which ranks the last candidates directly once few are left.
  The 35B's GR reads of up to 16 tokens over q8_0 weights take three launches instead of eight, with the same bits:
  the norm with its int8 activations, the down projection with its SiLU and the inject weights (`op_gr_down`), the up
  projection with the gated mix (`op_gr_up`; a GEMV and `op_gr_mix` where the up weights have another type). In a recorded
  graph QFN's GDN gate projection runs beside the state update, the attention's queries, KV rows and indexer side by side,
  and the routing beside the shared expert.
- `cuda/fbcu.cu` (fbcu): quantized GEMV (M <= 8 rows a pass, the full passes in one launch) and int8 `mma.sync` GEMM
  over the GGUF integer formats, GPU activation quantization (`cu_quant`), the grouped expert GEMV, and the grouped
  experts on the tensor cores for steps of 32 tokens or more (Inkling, GLM, DSF, M5N: 64; DSF's MXFP4 experts stay in GEMVs,
  no faster there at a prompt step's 4 rows an expert), which read each expert's weights once:
  experts with up to 16 rows in a tile of 16, the others in tiles of 32, both from a list of the step's tiles
  (`cu_mma_tiles`, `cu_mma_grouped`); NVFP4 ones on sm_120 in 4 bits, weights and activations (`fp4_parts`, `cu_fp4`:
  cuda/README.md). `Model::gemm` picks GEMV up to 16
  rows (32 for outputs <= 4096 wide), MMA above; Inkling's, GLM's and M5N's GEMV up to 8 rows, MMA in 32-row tiles up to 32
  (`CU_MMA32`), 128-row tiles above. The dense models' (`dn::Model::gemm`) takes the matrices of one input together: up
  to 64 rows of q2_K, q4_K, q6_K and the IQ types but iq4_nl run in `k_few` (`cu_gemm_few`; from 1, 2 or 3 rows by type:
  `cu_few`), 8 in about the time of one, with one quantization an input and a launch per type (GDN's qkv and gates,
  attention's q, k and v, the FFN's gate and up); the rest in GEMVs up to 4 rows, 32-row tiles up to 32 and 128-row
  tiles above. `cu_quant` needs `M * K % 256 == 0`.
- `rt/glm.cu`: GLM's ops. Attention runs q.K and P V on the tensor cores with f16 operands under an online softmax, a block
  per token, 32 heads and split of the keys (16 splits in steps of up to 16 tokens, 1 above 128; `k_attn_join`), 32 keys a
  tile. A sublayer's hyper-connection coefficients and its normed input take one kernel (`k_hc_in`), R in registers.
  Its float matrices (the hyper-connections', the router, the KDA's low-rank gates, the indexer's; `Model::gemm`) run in a
  GEMV that splits their long rows over many blocks, or where that would read many weights more than twice on the tensor
  cores (`op_gemmf`), as do the heads' absorbed k and v matrices above 16 rows.
- `rt/ink.cu`: Inkling's ops. Decode attention splits a row's keys over up to 32 blocks (4 on a window visit), a key
  a lane, and the last block to finish merges the splits; the depth mix is a block a token with every state in
  registers; decode rows' loop gates run in three kernels a set (down with the norms, up, norm; the q, k and v gates
  as one set, the FFN's as another) with bf16 weights (the packages' f32 gates hold bf16 values); routing ranks a
  row's experts in shared memory. SiTU writes the down GEMM's int8 activations itself, and decode attention those
  of the output GEMM (for formats of 32-element spans), as `cu_quant` would. In a recorded graph a visit's six
  attention projections run side by side (decode rows, the GEMV paths), as do its message mix and attention mix, the
  routing and the experts' input quantization, and the drafter's projections. The drafter's attention splits its
  context over blocks as decode attention does.
- `rt/m5n.cu` (`rt/m5n_ops.h`): M5N's ops, written for correctness first. The wide residual's read (a block a token)
  and write; GDP's recurrence as `k_kda`'s: a block per (head, 32 of its 64 state columns, segment), 8 groups of 32
  threads holding their 16 x 32 of the state in registers for the whole segment, a token three delta steps and its
  output; the gated norm; the step's K, V and index keys into the pages; the indexer's scores of queries past 2048
  positions, 16 a pass over the whole context (a block per 32 keys and 8 queries; for 1 or 2, per 64 keys and query),
  then an exact selection of each one's best 2048 (`k_idx_top`: the 2048th key, then the keys above it and the first of
  its ties, in order); attention as GLM's (q.K and P V on the tensor cores in f16, a block per token and split of the
  keys, 32 keys a tile; 32 splits at up to 2 tokens, 1 above 128; `k_attn_join`); routing (a warp a token) and the
  resident experts' plan; relu2; the resident experts' weighted gather and the latent's norm. Its quantized matrices and
  experts go through fbcu (`Model::gemm` as GLM's), the f32 ones `op_gemvf` / `op_gemmf`. `rt/m5n_vision.cu`: the
  encoder's patches, norms, SwiGLU and 2-D rotation; its GEMMs are the vision encoders' `op_hgemm`, its attention
  `rt/flux.cu`'s `op_attn128`.
- `rt/dflash.cu`: the DFlash2 drafter's ops: the taps, the context's K and V into the rings, the dynamic
  convolutions, q and k norms and rotation, the block attention (its context split over blocks, 2 key tiles each at
  least, and merged by the last, as Inkling's drafter's), the selector's walk over op_sample_cand's candidates (its top
  16 picked in shared memory). Its GEMMs are `Model::gemm`'s (the package's Q8_0 matrices through fbcu).
  `FB_DFLASH_DUMP=<file>` appends every step's rows' taps to the file and each block's drafts to `<file>.drafts`
  (drafting stays on while it does) for `tool/dflash_ref.py`.
- `src/` (fbop): the CPU experts through its int8 kernels (`rt/cpugemm.h`), highest ISA by default (`FB_CPU_ISA`
  caps it; `FB_CPU_DISPATCH=rows` prefers AVX2 for small calls on VNNI CPUs). `rt/glue.cpp` (baseline and AVX2):
  sampling scans, SwiGLU, axpy, activation quantization.
- **CUDA graphs** (`rt/graphs.h`, `cuda/launch.h`): at startup (and after a drain) every GPU job of up to `graphs`
  tokens records its launch plan per (job, T, wave) and is instantiated and uploaded; admission then closes.
  Unprepared shapes launch directly. Plans sharing a kernel sequence share an executable, updating only changed
  nodes. Below 128 MiB free VRAM no executable is created. A plan holds kernels only (`cu_launch` records them): a
  `cudaMemcpyAsync` or `cudaMemsetAsync` inside a graphed function runs once, while it records, and never again, so
  such a copy is a kernel (`op_copy`). Kernels are a chain unless `cu_mark` splits them into branches (`CU_FORK`,
  `CU_BRANCH`, `CU_JOIN`): those run concurrently, so they must not share memory one of them writes (fbcu's split-K
  workspace and `op_gemvf`'s partial sums included); direct launches ignore the markers.

## 9. Front end

- **Process**: one instance per user (named mutex / file lock); `fe/src/engine.rs` loads, unloads and restarts the
  engine (stop old, then spawn new with a fresh shared-memory session). On Windows the engine runs in a
  kill-on-close Job Object; on Linux with a parent-death signal. Engine settings come from `flashbang.yaml` plus
  front end arguments after `--`; model, image_model, image_loras, ipc, config and mode belong to it.
- **Two models**: a language model and an image model (2.8) can be loaded together, or either alone, in one engine:
  loading or unloading one starts the engine again with the other. `--model` can be given twice, one of each kind;
  `POST /engine` takes `{"model":<key>}` or `{"image":<key>}`, null to unload that kind's. With the image model alone
  the requests for text are refused (503).
- **Loading at start**: without `--model` the app starts with no model, or, with `auto_load` on (off by default;
  Settings page), with those loaded when it last ran (`last` in `desktop.json`, kept when an engine gets ready and
  when a model is unloaded by hand).
- **A starting engine**: its stats name the phase of the start (`loading`: reading the weights, uploading experts, ..)
  until its loop runs. Until then the status is `loading` and the dashboard's pill, the Model and Diffusion pages and
  the tray's status window show the phase; requests (the test query too) are taken and wait.
- **A stopped engine**: when the engine exits (it refuses to start, or crashes), its model stays selected with the
  status `error` and the last line the engine wrote (not a stats line) as the reason: the Model page (the Diffusion page
  for an image model), the Settings page and the tray's status window show it, and Restart engine or Load starts it
  again. While no engine runs, the front end reads and writes the settings with the engine executable's
  `--mode settings` (the same file, sections and defaults), so these pages keep working; the next start applies what
  changed. The front end remembers the settings in force while a model last ran (a restart setting keeps its old
  value until the restart); when that model stops with an error, they list what differs now and offer to put it back
  and restart (`/restart` with `{"undo":true}`).
- **Folders** (`fe/src/paths.rs`): the install folder (the executables; `rt/` beside the front end), the data folder
  (`flashbang.yaml`, `desktop.json` with the front end's own settings, logs in `local/flashbang/`) and the models
  folder. A checkout of the repository is its own install and data folder; an installed app keeps its data in
  `%LOCALAPPDATA%\Flashbang`, which updates and uninstalls leave alone. The models folder is `models_dir`, else
  `FLASHBANG_MODEL_PATH`, else `.cache/flashbang/models` in the home folder (the engine looks there for a `model`
  given as a file name alone, and the tools default to it). `models_dir` and `kv_dir` (passed to the engine as
  `--kv-dir`; `/paths`), `port`, `model_alias`, `image_alias`, `auto_load`, `chat_history` and `chats_dir` (`/server`)
  are set on the Settings page.
- **Saved chats** (`fe/src/chats.rs`): while `chat_history` is on (off by default; the Chat and Settings pages switch
  it), the Chat page saves each chat as `<id>.json` in `chats_dir`, else `chats` in the data folder: its
  options, its messages, their attachments (images as data URLs, text files as text) and the pictures drawn, the whole
  file written again through a `.part` file after each change. `/chats` lists them (title, time, message count; a JSON
  file without a `messages` list is not a chat), `/chats/<id>` reads, writes (PUT) and deletes them; ids are letters,
  digits, `-` and `_`. With history off these refuse (409) and nothing is read or written.
- **Port**: the API and dashboard are served on 127.0.0.1 at `port` (11434 by default; `--port` overrides it for a
  run). A new port from the Settings page is bound at once (or refused, if it is taken), the old listener closes and
  finishes its requests in flight, and the page moves to the new one; under `--port` it is only saved.
- **Packages** (`fe/src/catalog.rs`): a selection key is `<model>-<quant>` (`qfn-q3`), or a model id for an installed
  package of it. The catalog (built in; a `catalog.json` in the data folder replaces it) lists every package, whether
  it runs at full speed here (an MoE's weights apart from n-gram tables in RAM plus VRAM with 16 GiB to spare, a
  dense model's in VRAM with 4 GiB) and the QFN package to recommend (the largest published one that does, else the
  smallest). A download runs on threads of its own: 32 HTTP range requests of 32 MiB at once (the Hub's CDN gives a
  connection 2 - 3 MB/s), in file order, to the CDN address the Hub redirects to (asked for again every half hour,
  since the Hub allows 3000 redirects in 5 minutes), written into a preallocated `.part` file as they arrive. A
  connection silent for 30 s is dropped and its chunk asked for again (20 tries; a chunk that runs out stops the
  download). Finished chunks are kept in `.part.json` (a cancelled or broken download resumes), then the whole file's
  SHA-256 is checked before it takes the package's name. The catalog's `residual_views` are Residual view's projections
  (2.8), `residual-view-<language model>-<image model>.bin`, downloaded the same way.
- **Updates of a package**: a model whose checkpoint was replaced by a newer one of the same shape has the older
  packages' stem as `was` in its header (`model/info.h`; DeepSeek V4.1 Flash's 1017). An older package that is
  installed keeps the key and everything that goes by it, and runs as before: `engine::Package::path` is its file until
  the newer one is in the models folder. Only the newer one can be downloaded. Its page (Model or Diffusion) shows the
  older one in pink with an Update button beside Load; once that download is checked and has its name, the older file is
  deleted, or, while the engine runs it, as soon as it does not (the `replaced` setting in `desktop.json` lists what is
  to go; the button is then Switch to the update, which starts the engine again with the newer one). Nothing else
  deletes an older package by itself.
- **LoRAs** (`fe/src/loras.rs`) for the image model: the `.safetensors` files in the models folder and, with its
  folders, its `loras` folder. Only their headers are read: the names that the checkpoint, Diffusers and kohya's
  trainer give the matrices (a block's q, k and v also as one), `lora_A` / `lora_B` or `lora_down` / `lora_up`, and
  alphas. Matrices of the blocks that see input pictures are left out; DoRA, LoKr and LoHa files, other models' and
  broken ones are listed with the reason and cannot be switched on. The set (`loras` in `desktop.json`: file, on,
  strength) goes to the engine as a list, in a `loras` frame after each change and in `local/flashbang/loras.txt` for
  its start. Without `auto_load` every LoRA is off when the app starts, its strength kept, but for a distillation
  LoRA: one of `DISTILLED`, known by its size and the SHA-256 of its first MiB (MOSS-Image's turbo LoRA: the rank-8
  cut, and the original that 0.14.2 downloaded), which has its steps in the list and in `/loras`, and there a name of
  its own (`title`: "MOSS-Image Turbo") that the Diffusion page shows in place of Civitai's. The first time a package
  of its model starts to download, the first of them comes too, from the Hub, with what Civitai says of it (of the
  original, for the cut), in force; `distilled` in `desktop.json` names the models it came with, and deleted it does
  not come again. `/loras` gives the files (each with the image model it is for),
  the set, the engine's answer and the downloads, and takes `{"action":...}`: `set` (file, on, strength; null for the
  usual one), `delete`, `look_up`, `download` (model, version), `cancel`, `key`; `/loras/about` what is known of a
  file.
- **Civitai**: `/loras/search` (`q`, `nsfw`, `cursor`) asks Civitai's API for LoRAs of the base models `Flux.3 Klein`
  and `Flux.3 Klein-base`, 100 a page, and lists each page by downloads, those of a LoRA's versions for these two
  only. The dashboard asks for the first page when it opens, if an image model is installed. Civitai's search looks at
  names only, so the first page for keywords is its finds and those of the 100 most downloaded with every word in their
  tags, trigger words or creator, then those with some only in the description. Without `nsfw` nothing marked so or
  with a crude word in its name (`CRUDE`) is listed and only pictures of the tamest level; with it, nothing marked as of
  real people or minors. Where none of a LoRA's versions for this model has a picture to show, its versions for other
  models lend theirs. A download goes
  to `loras` as a package's does, against Civitai's SHA-256, and what Civitai says of it into `<name>.civitai.info`
  beside it, from which come the name, the trigger words, the description and the usual strength: 0.75 for one made on
  the undistilled base, else 1. `look_up` fetches that for a file from elsewhere, by its SHA-256. Most files need an
  account: `civitai_key` in `desktop.json` is sent only to civitai.com and only with downloads, and the page learns
  only whether there is one.
- **Updates** (`fe/src/update.rs`): an installed app checks the GitHub repository's latest release (`update_repo`,
  `StuartRiffle/Flashbang` by default) at startup and daily; installing runs its `Flashbang-Setup-<version>.exe`
  silently and quits, and the installer starts the app again. `installer\build.bat` builds the installer (Inno
  Setup 6, per user, no administrator).
- **Shared memory** (`rt/shared.h`, `fe/src/ipc.rs`, same layout): 4 KiB header, 64 MiB command ring, 8 MiB reply
  ring (SPSC, reliable), a 16-slot ring per kind of state record (HELLO, STATS, MEM, CONFIG: a late reader takes every
  record it missed, oldest first) and an overwriting 256-slot journal for EVENTS and STEP; neither blocks the engine. Frames are `u32 length | u16 type | u16 flags | payload`.
  A full reply ring fails the session rather than losing tokens.
- **Frames** (`rt/net.h`): front end -> engine `submit` (id, sampling, stops, prompt ids, images, cache points,
  minimum new tokens, penalties, logit bias), `image` (id, size, steps, previews, seed, prompt ids), `loras` (2.8),
  `cancel`, `set`, `heap`, `tensor`. Engine -> front end `hello`
  (telemetry rows, slots, pages, context, split, vision, MTP streams, model path, memory and tensor catalogs),
  `events` (32-byte spans; QFN's two `experts` rows hold zero-length marks: a batch of misses reaching the CPU, aux
  its experts, and a promotion plan's slot-map patch on a GPU, aux its swaps), `stats` (250 ms JSON, with expert
  misses and promotions a second; Windows: each GPU's WDDM budget and usage), `mem`, `step`, `seq`, `config`,
  `tokens`, `heap`, `tensor`, `picture` (an image's step done, or a preview's or the picture's RGB, 1 MiB a frame),
  `loras` (the set's bytes, the room, why it is not in force).
- **Sampling is in the engine** (logits never leave it): bias, penalties, minimum-token stop masking, temperature,
  top-k, min-p, top-p (`Seq::adjust`, `Model::sample`; QFN's candidate rows `Model::sample_cand`, 3.4). M5N's
  without top-k (its default) sorts only the logits above min-p's floor, not its whole vocabulary.
- **API** (`fe/src/http.rs`, `api.rs`, `text.rs`): `/v1/chat/completions` (streaming, reasoning as
  `reasoning_content`, images, Qwen XML/JSON, DeepSeek DSML (also the plain inner tags it sometimes writes), Inkling
  JSON and Mistral `[TOOL_CALLS]name[ARGS]{..}` tool calls with their arguments streamed as they come, stable indices; Inkling's turn is message blocks, its thinking blocks the reasoning and its text
  blocks the content; `reasoning_effort` none is its least effort, which still thinks: its model card says so, and
  kept from a thinking block, or given an empty one, it writes its reasoning as the answer or opens another; Qwen4's
  template, known by its generation prompt with thinking off ending `<think></think>`, takes low, high, xhigh and off:
  none and minimal are off, medium is high, and its turns are compact, `<think>reasoning</think>answer`; Mistral 5
  Nano's template (its recipe's own asset: mistral-common v15's prompt as text, its control tokens by name; known by
  `[MODEL_SETTINGS]`) states the effort in `[MODEL_SETTINGS]` before the first user message and takes low, high and max
  (none and minimal are low, medium is high, xhigh is max; without one, `enable_thinking` false is low: the model has
  no thinking off), keeps every system message where it stands (for the other models they are joined into one at the
  start) and prefills nothing: the model opens `[THINK]` itself, its turn `[THINK]reasoning[/THINK]answer` and its calls
  after that; its control tokens are read by id (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]` and `[ARGS]` decode to
  noncharacters, `text::MISTRAL_MARKS`), so text that spells their names stays text, and its tool results' images go
  in the order of their calls, as the template writes them; sampling
  values a request leaves out, or sets to null, are its model card's recommendation for thinking or not, as the
  prompt opens the reasoning or not (Mistral 5 Nano's generation config's either way: temperature 1, top-p 1, min-p
  0.005, no top-k), without a presence penalty (it costs the plain sampling path and MTP chains),
  else the server's: temperature 1, top-p 0.95, top-k 20, no penalties (`api::recommended`)),
  `/v1/responses` (`fe/src/responses.rs`: the request becomes
  a chat request and chat's output becomes the response's items and stream events, so every model works as on
  chat; stateless: `store` is false and `previous_response_id` is refused; function tools only; reasoning items
  carry the reasoning as `reasoning_text`, and as `encrypted_content` when `include` asks, base64 and not secret,
  read back from a later request's input), `/v1/completions` (with
  `suffix`: fill-in-the-middle), `/infill` (llama.cpp), `/v1/models`, `/health`; control: `/engine`, `/settings`,
  `/server`, `/restart`, `/snapshot`, `/heap`, `/tensor`, `/test`, `/speed-test`, `/ws` (telemetry for the UI),
  `/chats` (saved chats, above), `/loras`, `/loras/about` and `/loras/search` (above), `/chat/tokens` (a chat
  request's prompt tokens, its images' included, and the context: the Chat page's meter); any other path is a JSON 404
  naming it. No grammar constraints, logprobs or `n > 1`. `/v1/models` lists the loaded package's name and
  `model_alias`
  (`local-model` by default, empty for none), which names whichever model is loaded; a request's `model` selects
  nothing, every request goes to the loaded model, and replies carry its name.
- **Images API** (`fe/src/images.rs`): `/v1/images/generations` on the image model. `size` `<w>x<h>` (multiples of 16
  from 64 to 8192, up to `image_max_mp`) or auto, `n` up to 10 (one after the other), `quality` low, medium or high (a
  quarter, half or all of the model's steps, or of a distillation LoRA's in force, 3 at least: FLUX 3's 4, 8 or 16,
  MOSS-Image's 7, 14 or 28, with its turbo LoRA 3, 3 or 4; auto: all),
  `output_format` png, jpeg or webp with `output_compression` (webp: lossless), `response_format` b64_json or url (a
  data: URL), `stream` with `partial_images` (up to 3: the picture as far as it is). Beyond OpenAI's: `steps` (1 - 100),
  `seed` (an image's comes back with it; the same one gives the same picture), and with `progress` true a stream has an
  `image_generation.progress` event a step. A transparent background is refused, and `/v1/images/edits` is not there.
  `/v1/models` lists the image model after the language model, and `image_alias` (`local-diffusion` by default, empty
  for none), which names whichever image model is loaded.
- **Reasoning budget** (`api::reasoning_budget`, `Seq::think`): a share of the output limit by reasoning effort (the
  `reasoning_budget` settings), or a request's `reasoning_budget_tokens` as in llama.cpp. Past it, at the end of a
  character, the engine forces a close in the model's voice and `</think>` (Mistral's `[/THINK]`) instead of samples,
  so the turn still answers; no draft is made for a token that may be forced. Mistral 5 Nano's reasoning is not opened
  by the prompt: its budget counts from the first token, one more for the `[THINK]` the model opens with, and a budget
  of none forces `[THINK]` and the close. Qwen, DeepSeek, GLM and Mistral 5 Nano: Inkling's thinking has none.
- **Code completion** (`fe/src/fim.rs`): the suffix is left out of the prompt (the model completes better without
  it) and only decides where a completion ends. Cache points at the start of the cursor's line, after other files
  and every 512 tokens keep keystrokes cheap. Mistral 5 Nano has none (Qwen's FIM token ids are text in its
  vocabulary, and its own format is not known to be trained): a `suffix` or `/infill` is refused. Its plain
  completions get the `<s>` its tokenizer does not add, and its control tokens come back by name.
- **Images** (`fe/src/vision.rs`, `rt/vision.h`): the front end decodes and resizes (Pillow-compatible bicubic,
  sides multiples of 32, up to `vision_max_tokens`), expands each `<|image_pad|>` to nx x ny pads and sends the RGB.
  The encoder (Qwen3-VL ViT, 27 blocks of 1152, 2 x 2 merger to the model's width) runs as a step on `vision_gpu`;
  its rows replace the pads' embeddings. Positions: an image's tokens share t and add (row, column); text after it
  continues max(nx, ny) later. The front end picks the plan and pad token by the chat template (`vision::Kind`).
  DeepSeek's: 2.3. Inkling's (`rt/ink_vision.h`, llama.cpp's inkling2v): the image as it is (resized only past
  `vision_max_tokens`, to sides of multiples of 40), its `<|unused_200054|>` (after `<|content_image|>`) expanded to
  (w / 40) x (h / 40) pads, rounded up; the encoder pads it right and bottom (a ViT of 23 blocks of 1024 over 20 x 20
  patches with a CLS token, 2-D rotary embedding and layer scales; a 2 x 2 merge and a GELU MLP to 2304), and the text
  model takes its rows as they are, at consecutive positions. GLM's (`rt/glm_vision.h`, llama.cpp's glm5v): a canvas
  of sides of multiples of 28 (16 to `vision_max_tokens` tokens, 8000 at most), the image scaled into its top left on
  black, its `<|image|>` (between `<|begin_of_image|>` and `<|end_of_image|>`) expanded to (w / 28) x (h / 28) pads;
  a ViT of 24 blocks of 1024 over 14 x 14 patches in 2 x 2 merge order (RMSNorm, q and k norms, 2-D rotary
  embedding, SwiGLU clamped at 10; q8_0 weights made f16 when placed), a 2 x 2 merge and a clamped SwiGLU MLP to 4096.
  Mistral 5 Nano's (`rt/m5n_vision.h`, mistral-common's plan; 2.9): the sides scaled together to 1540 at most (and
  further while the tokens would pass `vision_max_tokens`), each rounded up to a multiple of 28 and the image resized
  to that, a transparent one over white; its `[IMG]` expanded to (w / 28 + 1) x (h / 28) pads, a row of w / 28 `[IMG]`
  and an `[IMG_BREAK]` for each row of tokens, the last break an `[IMG_END]`; the encoder writes every one of those
  rows (the breaks' and the end's: `mm.img_break`, `mm.img_end`, 2.6), and the text model takes them as they are, at
  consecutive positions.
- **UI** (`ui/`, plain JS modules, Canvas 2D / WebGL 2, no build step; the front end embeds the files at build
  time): timeline of every lane, the experts' marks and the KV store's copies and files, load strip (right-click: the
  pinned category, the span), expert cache miss heatmap (a mixture of experts' only: a row per layer, a column per step of a
  wave, so it stands still while nothing runs; black when every expert the step used was in VRAM, else a black body's
  colors by how many missed, red to bluish white, on a log scale; a gain under it, from max (one miss shows) down to
  1/256 of the misses a color stands for, and Clear; hidden with the upload policies, whose misses send no marks), KV
  page table (the first 1024 pages, widened while higher ones are in use or kept), Residual view (2.8; `ui/dream.js`,
  with the 35B only: with a projection loaded the newest picture beside its settings, or across the card above them in
  two columns (the corner button), and Clear; without one the status panel says what is missing and downloads the
  projection; rolled up until it is opened; a click on the picture opens it over the page, where it stays while newer
  ones come and the arrows lead through the last 100, each with the words it was painted at); these roll up to their
  headers and go where their headers are dragged: in columns a and b under the timeline or c beside it ("full width":
  c under it too), a column without a card shown giving its room to the others, the places and which are rolled up kept
  in the browser; streams under the timeline and columns a and b
  (with Residual view on an eye in each row: whose state the pictures show, a click keeps them there; token bands or
  80x25 consoles, and the images being made: their steps and a thumbnail of each picture that goes to the client, its
  previews and the finished one, which stays 15 s; a click opens it over the page),
  the status panel (tokens / s over the last second, or half of it after a jump; the speed record is the highest that
  showed, kept in the browser until Reset), Memory page (bars; redrawn once a
  second, and when a memory report arrives), Model (what is loaded, why it stopped or what waits for a restart; the
  language models, then the loaded one's settings, section 10: a row per model with a cell per package: size colored
  by fit, installed, loaded (lit) or a download's progress; beside the list its selected package's details and
  actions: download, cancel, resume, load, unload, delete, the one a click on a cell asks for next pulsing; updates),
  Diffusion (the same for the image models, or that the catalog has none; under them the LoRAs for the loaded one, every
  image model's while none is, a switch, a strength
  from 0 to 2 (the number beside it takes -10 to 10), the trigger words, the description and Delete each, and
  Civitai's, the most downloaded first and a search, as a list or with pictures (`ui/loras.js`: descriptions from
  there become a few kinds of DOM nodes, never HTML, with http(s) links only; pictures come straight from its server);
  then the loaded one's settings), Tensors (tensor viewer), Chat (below), Settings (the machine's and the server's,
  section 10). While settings wait for a restart, or the engine stopped, the header has Restart engine
  on every page; it also has Loop story (`/test` with `{"stories":true}`, or false: stories about cats back to back,
  each in another of the scenes in `fe/src/stories.txt`, run by the front end until it is turned off, whichever pages
  are open), Test query (the next of the 40 in `fe/src/queries.txt`, each with
  its most tokens, 500 to 3000: code, JSON, stories, tables, letters, other languages), Test prefill (`{"prefill":true}`: up to 32K tokens of this file, which
  no cache has or keeps, for one token, or 30 s of it) and Test image (`{"image":true}`: a 512 x 512 cat, its coat,
  scene and style drawn by lot). During startup the conductor keeps the telemetry going while a helper thread runs the
  long phases (`expert_preload_all`'s reads, a span per expert on the IO rows; building the stages), so the timeline
  moves. Telemetry arrives batched over `/ws?batch=1`; a browser that connects gets the latest machine metrics, hello,
  memory report, stats and settings, in that order (the metrics are sampled only while a browser watches, so they can be
  the oldest).
- **Chat page** (`ui/chat.js`, `ui/markdown.js`): a conversation with the loaded model over `/v1/chat/completions`
  (streamed; Stop drops the request, which cancels it), for quick questions and to see that a model works. Each chat
  has its own system prompt, reasoning effort and temperature. Attachments, by the button, pasting or dropping: PNG,
  JPEG, GIF, WebP and BMP images up to 20 MB (data URLs; they need `vision`) and UTF-8 text files up to 1 MB (in the
  message as a fenced block after the file's name). Replies are Markdown built as DOM nodes, never HTML (links only
  http(s) and mailto; an image is a link, nothing is fetched); the reasoning folds above the reply, and a line below
  gives the model, tokens, tokens / s and the time to the first token. Any message can be deleted (with undo) and the
  last one regenerated or answered. The context meter is `/chat/tokens` of the conversation as the next request would
  send it (smaller than the last reply's usage when the template drops earlier turns' reasoning), plus the reply's
  tokens while it streams. Saved chats: above. With an image model loaded the requests carry a tool, `generate_image` (a
  prompt and a shape: square, landscape, portrait, wide, tall, of 1 megapixel or `image_max_mp`; its description has the
  model draw a message that is plainly an image prompt by itself without asking): the page sends each
  call to `/v1/images/generations` (its prompt with the first trigger word of each LoRA in use that it has none of),
  shows the steps and previews, then the picture, and tells the model for its next message, up to 4 rounds a reply. In
  later requests a picture is its tool call, or a line of text while no image model is loaded. An image model alone
  draws each message as it is written.
- **Tray** (`fe/src/desktop/windows.rs`, Windows): a menu that loads the installed packages that have loaded here
  before (`loaded` in `desktop.json`, kept when one first gets ready), unloads either kind, and opens the dashboard's
  Model page for the others (and an update when there is one), and a status window with the last 10 s of tokens / s,
  expert cache hits and MTP drafts kept, a download's progress, or with nothing installed the package to start with
  (it opens by itself then). Its Model button offers the same packages, the Model page and cancelling a download (with
  none of those but the page, it opens the page); its Dashboard button brings forward a browser window whose active
  tab is the dashboard (by title), else searches the browsers' tab strips (not their pages, at most 1.5 s), else opens
  a new tab.

## 10. Settings (`rt/config.h`)

Defaults, then `flashbang.yaml` (data folder; written with every default commented out on the first run), then
the running model's section of it, then `--<key> <value>`. The UI changes them through `set` frames (with no engine
running, through the engine executable's `--mode settings`, section 9) and every change is saved to the file; a
setting at its default, the model's own (`model/*.h`) included, stays commented out. Classes:
**live** (next step), **drain** (rebuilds memory with nothing in flight, see 6.4), **restart** (the front end
restarts the engine; one changed back no longer waits for it). Every setting's help text is in the table in
`rt/config.h`.

The UI (`ui/settings.js`) has the per-model settings on the Model page, under the language models while one is loaded,
loading or stopped: a switch and a VRAM budget per GPU, the layer split, context, KV cache, streams, formats, drafts,
image input, hacks (Refusal override, the abliteration, and Tail skip) and the RAM caches, with scheduling, drafting and long context folded
below; and on the Diffusion page, under the image models and their LoRAs, the loaded one's (its GPU, its share beside
replies, the largest picture). The
Settings page has the rest: server, loading at
start, folders, CPU, prompt cache, serving, and the arguments that start the app with the values shown (the settings
changed, or every one; `/server` gives those that say where its files are). The tooltip of a row's name has its key in `flashbang.yaml` or
`desktop.json`. A setting at its default shows as Auto, with what it came
to (choosing Auto writes the default, which the file keeps commented out), and restart settings are marked.
`expert_policy` and its upload settings, `prefill_budget`, `prefill_workers`, `prefill_overlap`, `promote`,
`sample_candidates`, `reserve_mib`, `poll_spin_us`, `poll_max_us`, `stats` and `yarn_original` are only in the file
and on the command line. Where one is not at its default, its page lists it with a button to put it back.

Per model: a section at the end of the file, named by the model's id (`qfn:`, `27b:`, `9b:`, model/models.h), holds
its own values over the shared ones (indented `key: value` lines). The engine finds it by the package's file name
(`settings:` at startup names the values in force) and checks that against the tensors once the model is open. What
describes the model (its GPUs, split and VRAM, context, slots and KV pages, formats, waves and graphs, drafts, images,
expert and n-gram caches: the `per_model` list in `rt/config.h`) is saved there when the UI changes it, and so is any
setting the section already has; a value equal to the shared one leaves the section. A shared value of such a setting
holds for every model without its own. What is shared is what describes the machine or the clients: a split or KV page
count tuned for QFN can keep a dense model from starting, or slow it. `gpus: 2` without brackets, a count in files of
0.8, means the first two.

## 11. Correctness tools

- `rt/ref.cpp` (fbref): a plain f32 CPU reference of the QFN forward pass. `dbg=1` prints per-layer stats, `dump=1`
  named intermediates.
- Goldens: reference greedy continuations (Strata for QFN IQ3_S, `tool/m5n_ref.py` for M5N, llama-server for the rest,
  `tool/oracle.py`); `--mode test` teacher-forces them and counts argmax agreement. Misses with small logit gaps are
  near-ties (int8 activation rounding, CPU/GPU expert split); bugs miss early, often, with large gaps.
- `tool/m5n_ref.py`: a PyTorch reference of M5N's forward pass (2.9) over a text GGUF of `tool/m5n_pack.py`, f32 on one
  GPU, the weights dequantized as they are used (the routed experts from host memory); no GGUF of M5N runs in
  llama.cpp. `python -I tool/m5n_ref.py <text.gguf> --tok <folder with tokenizer.json, chat_template.jinja,
  generation_config.json> --golden <out.json> [--long <text file>]` writes goldens of `tool/oracle.py`'s prompts (or its
  long ones) in its format, `<out>.txt` for `--golden`; `--ids 1,..` prints each greedy step's best logits, `--dump`
  the last token's residual after each block (`FB_M5N_DUMP=<prefix>` with `--graphs 0` writes the engine's, the step's
  rows after each block, to `<prefix>.<step>.<block>.f32`).
- `tool/m5n_vis_ref.py`: a PyTorch reference of M5N's vision encoder over its vision GGUF. It reads an image as `--mode
  vision` does and writes the block the engine emits to `<image>.ref.f32`; `--cmp <image>` compares the engine's
  `<image>.f32` with it; `--round f16|bf16` rounds where the engine (f16) or vLLM (bf16) does, for the scale of that
  noise; `--make <picture> <image> --size WxH` crops and resizes a picture into an input.
- `tool/m5n_pack.py` converts M5N's checkpoint into its text (by quant), MTP and vision GGUFs (2.6, 2.9); `tool/m5n_tok.py`
  its `tekken.json` (v15) into a tokenizers `tokenizer.json` (byte-level BPE, ids the rank + 1000, the 1000 control
  tokens as added tokens 0 - 999, the merges rebuilt from the ranks).
- `tool/checks.bat`: unit checks of attention/YaRN/indexer, graphs, kernel fusion, M5N's ops (`tool/check_m5n.cu`:
  against host versions on random inputs, the wide residual, norms, GDP over segments with drafting buffers and
  checkpoints, attention and its indexer over shuffled pages and tied scores, routing and the latent), sampling, expert
  exchanges and schedules, heap accounting, ZIP loading, CPU GEMM dispatch, shared memory, terminal, memory-planner and
  chat Markdown JS. `cd fe && cargo test --release` covers the front end.
