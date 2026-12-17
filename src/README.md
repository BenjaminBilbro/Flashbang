# fbop

CPU GEMM kernels over GGUF-style quantization formats and x86 ISAs: `C[M x N] = A[M x K] * W[N x K]^T`, W the
weights in their raw blocks, A the activations, C written in any activation format (fused output conversion).
Flashbang computes its CPU experts with these kernels (`rt/cpugemm.h`). `fbop_bench.cpp` is a standalone verifier and
benchmark.

## Build and run

Windows (MSVC, found through vswhere): `src\build.bat` -> `src\fbop.exe`. Linux: `src/build.sh` -> `src/fbop`
(`-O3`: at `-O2` GCC does not unroll the register tiles). On Linux AMX needs kernel 5.16+; the tile state is
requested with `arch_prctl(ARCH_REQ_XCOMP_PERM)` at CPU detection.

```
fbop                                       verify + time everything runnable here (M=64 N=2048 K=4096, 1 thread)
fbop -w q4_K,iq2_xs -a q8_K -o all         a subset, all output types
fbop -i avx2 -t 16 -m 512 -n 4096          one ISA, threaded, bigger
fbop --verify                              correctness only (against an fp64 reference from the scalar decoders)
fbop --verify --vsize 45x512x4352          verify at another size
fbop -i avx2 -m 256 --kc 1024 --mc 64      override the packed paths' K block / row block
fbop --profile 2 -i avx2 -w q4_0 -a q8_0   sampling profile -> prof/<kernel>.txt (annotated disassembly)
fbop --list
```

Weights are random valid blocks; activations are quantized from N(0, 1). Verification runs every kernel on small
problems that cover K and row blocking, row tails, threading and the direct paths.

## Layout

- `formats/*.h`: one header per format: block layout, scalar reference decode, SSE4.2 and AVX2 decoders (the
  AVX-512 tiers reuse the AVX2 decoders), quantizers for activation and output formats. `formats/all.h` lists them.
- `simd.h`: the per-ISA vector layer (int8 dot via maddubs / VNNI, fp32 FMA, generic decode glue).
- `gemm.h`: micro-kernels (int8 dot, fp32 dot, fp32 outer product, AVX512-BF16) and the direct and packed drivers.
  `amx.h`: AMX int8 / bf16.
- `isa/*.cpp`: one translation unit per ISA, each with its own `/arch` flags and namespace (`FB_NS`), so no inline
  code is shared across `/arch` flags. Link the baseline objects first: shared COMDATs then resolve to the
  non-`/arch` copies.
- `common.h`: types, format and ISA ids, the kernel registry. `cpu.h`: CPU feature and topology detection.
- `profiler.h`: a suspend-thread RIP sampler (Windows, DbgHelp symbols, dumpbin disassembly) or perf_event /
  CPU-time sampling (Linux).

## Kernels

Compute paths: `f32` (both sides decoded to fp32), `i8` (weights decoded to int8 with a per-4-lane scale and
offset, activations Q8_0 / Q8_1 / Q8_K), `bf16` (AVX512_BF16 dot), `amx-i8`, `amx-bf16` (weights packed per panel).

- **Direct driver** (few rows: up to 2 register tiles, or M < 32 for float weights): decodes weights on the fly,
  which suits GEMV and weight streaming.
- **AVX2 int8, up to 8 rows** (`mk_i8b`): the formats whose sub-block scales are small integers (the IQ formats with
  `dec256u`, Q2_K, Q4_K, Q5_K, Q6_K) against Q8_K: vpmaddwd applies the scales, int32 sums over each 256 block, one
  float step per block; Q2_K's, Q4_K's and Q5_K's mins come in once per block from Q8_K's group sums. Those three take
  it at any row count (4-row tiles), about twice the packed path's speed (Q5_K and Q6_K at one row: 36 and 27 GOP/s
  against 19 for `mk_i8`).
- **Packed driver** (more rows, BLIS-like): per panel of up to 512 columns, K block and row block, each weight
  micro-panel is decoded once into an L1-sized buffer (int8 records, or fp32 transposed for a 6 x 16 outer-product
  FMA kernel) and reused by every row tile. A persistent thread pool splits N panels, and rows when there are fewer
  panels than threads.
- **SSE4.2 int8**: outer products of 4 columns x 4 k per vector with int32 sums over each scale group and one float
  step per group (on Westmere the dot form's per-chunk float scaling cost as much as the int8 math). Activations are
  biased to unsigned so pmaddubsw needs no sign fixup; low-bit formats add up to 4 pmaddubsw in int16 per pmaddwd,
  bounded by each decoder's max |q| (`qmax` in `gemm.h`).
- **AVX-VNNI / AVX512-VNNI int8** (`PathI8V`): the same outer-product scheme with vpdpbusd, 8 / 16 columns x 4 k per
  vector, int32 sums over the whole scale group, weight micro-panels transposed in registers.
- **AMX**: `amx-i8` packs a 256-column panel once and runs 16 x 16 blocks with fp32 sums in registers, one tile dot
  per scale group (below 32 rows it uses the VNNI path). `amx-bf16` decodes weights to bf16 with the scales folded
  in and blocks like GotoBLAS (256 columns x 512 k of packed weights in L2, 32-row A slices in L1).

## Known limits

- `amx-i8` reaches a fraction of the tile peak at K = 32: every scale group needs its own tile store and fp32
  rescale. Formats with 16-wide groups gain least.
- Folding K-quant / IQ integer sub-scales into int32 per 256 with Q8_K activations (as fbcu and AVX2's `mk_i8b` do)
  would remove most per-group fp32 work in the VNNI and AMX epilogues.
- The `bf16` path still decodes weights per 4-row tile (direct driver); a packed bf16 path would scale with M.
- Threaded runs are verified but not tuned for multi-socket NUMA.
