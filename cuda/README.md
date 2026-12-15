# fbcu

CUDA matrix kernels over GGUF-style quantized weights, used by Flashbang for every quantized weight matrix (the
dense layers, the lm head and the experts): `C[M x N] (f32) = A[M x K] * W[N x K]^T`, with W in its raw GGUF blocks
and A in f32, quantized on the GPU to int8. All integer weight formats of `src/formats/` are supported (`cu_supported`);
float weights (f32, f16, bf16) use `op_gemvf` in `rt/ops.cu` instead.

## API (`fbcu.h`)

```
cu_init()                                     once per device: the IQ codebooks, the split-K workspace
cu_quant(w, A, M, K, act)                     A -> int8 activations for weight type w (M * K % 256 == 0)
cu_gemm(w, W, ldw, act, C, M, N, K, path)     CU_AUTO: GEMV for M <= 8, else the tensor-core GEMM
cu_gemm_few(w, mats, ldw, act, M, K)          up to 64 rows times up to 4 matrices of one type (CuMats) in one launch,
                                              after cu_quant(.., CU_FEW); cu_few(w, M, K): where it beats the GEMV
cu_gemv_grouped(w, W, ldw, wstride, ng, gslot, off, rows, gmax, act, C, N, K)
                                              MoE: group g multiplies the matrix at W + gslot[g] * wstride with the
                                              activation rows off[g] .. off[g + 1] (through rows[]); ng on the device
cu_mma_tiles(w, K, ng, off, gmax, tiles)      the same on the tensor cores: the step's tiles, then the multiply, after
cu_mma_grouped(w, W, ldw, wstride, tiles, gslot, off, rows, gmax, rmax, act, C, N, K)
                                              cu_quant(.., CU_GROUPED)
cu_fp4(w, K), cu_fp4_parts                    whether w runs on the FP4 tensor cores (NVFP4 on sm_120), and how
```

Kernels launch on the calling thread's default stream. The engine builds `fbcu.cu` with `--default-stream
per-thread`, so each GPU lane's kernels go to its own stream, and all launches go through `cu_launch`
(`launch.h`), so CUDA graph capture (`rt/graphs.h`) sees them; `cu_mark` there splits a recording into branches that
run concurrently (the workspace of the MMA's split K and of `cu_gemm_few` is one per device: no two branches may use
it). W must be 16-byte aligned with 16 bytes of readable tail padding.

## Kernels (`fbcu.cu`)

- **Decoders**: one per format, 32 elements -> int8 words + scales, mirroring the scalar `dec_ref` of
  `src/formats`, so results match the CPU reference up to fp32 summation order. All word-level: funnel-shift loads
  for 2-byte aligned blocks, borrow-free byte subtracts, bit and nibble spreading by multiplies, `__byte_perm`
  16-entry tables, signs applied per word.
- **Activations** (`cu_quant`): int8 with one scale per span of one float weight scale (32, or 64-256 for K-quants,
  IQ, q1_0, q2_0 and ternary formats), plus `scale * sum` per min group for formats with mins. The GEMM can then sum
  whole spans as integers.
- **GEMV** (`k_gemv`, M <= 8 rows per pass): one warp per output row of W. Each step copies the row's next 1024
  elements into shared memory with 16-byte loads; lane l decodes chunk l and `dp4a`s it against each activation
  row.
- **5-8 rows** (`k_gemv_w`): two W rows per warp, each activation chunk loaded once for both (at 8 rows the
  activation loads, not the weights, bound `k_gemv`).
- **Grouped GEMV** (`k_gemv_g`): the same warp loop per (expert group, two W rows) for the MoE experts.
- **Few rows** (`k_few`, M <= 8, 16, 32 or 64): W is the 16-row operand of the int8 `mma.sync`, the activations its 8
  columns, so up to 8 rows cost about what one does. One block an SM, 8 warps of 16 W rows that step through K together,
  256 elements at a time, while `cp.async` copies the raw blocks and the activations of the next steps. Each lane
  decodes its part of the operand in registers (`FewDec`; q4_K's nibbles come by `ldmatrix`), an IQ codebook from a copy
  in shared memory. The steps of every 128-row group of the launch's matrices form one line, cut evenly between the SMs; blocks
  that share a group leave their sums in the workspace, and the last one adds them up. It takes q2_K, q4_K, q6_K and the
  IQ types but iq4_nl, all with one float scale per 256 elements and one activation order (`few_pos`), so one `cu_quant`
  serves every matrix with the same input.
- **GEMM** (`k_mma`, M > 8): 128 x 128 x 128 tiles (or 32 x 128 x 128: `CU_MMA32`, `cu_mma_grouped`'s `bm`), 8 warps
  of 64 x 32 (16 x 32), `mma.sync` int8 (m16n8k32 / m16n8k16),
  `ldmatrix`. Raw W blocks are staged in shared memory with `cp.async`, prefetched under the previous step's MMA (A
  double buffered), and decoded there. int32 sums run over each span of one float scale, adding integer sub-scales
  with one IMAD per group; one fp32 multiply-add per output and span. Formats with a float scale per 32 elements
  pay that per 32, which is what limits them. With too few output tiles to fill the GPU, K is split over blocks
  and `k_ksum` adds the partial sums.

- **FP4** (`k_fp4`, `k_quant_fp4`): NVFP4 on the FP4 tensor cores of sm_120 (RTX 50, RTX PRO Blackwell), where `cu_fp4`
  says so: K a multiple of 256 up to 4096, N of 128, code for sm_120a (`FB_SM120A`). Both operands stay in 4 bits: the
  raw GGUF blocks (E2M1 values, a UE4M3 scale per 16) are the 16-row operand of `mma.sync` with block scaling, the
  activations, in the same format plus a float a row, its 8 columns. One kernel for a matrix (`CU_FP4`) and the grouped
  experts (`CU_GROUPED` picks it): blocks of 128 W rows by up to 64 columns, 256 elements a step, the next step's copied
  under the MMAs. 4-bit activations are coarse (10% rms error on Gaussian rows, int8 0.6%), so by default
  (`cu_fp4_parts` 2) a row goes in as two columns, its E2M1 value and the rounding error of that (0.9%); 1 is what other
  engines run on NVFP4 checkpoints. The other paths decode NVFP4 to int8.

## Performance notes

- GEMV is memory-bound for 4-8 bit formats on GPUs at full clocks; on power-capped GPUs the SM clock drops under
  GEMV and decode instructions per byte set the speed.
- GEMM time is flat for M = 9..128 (one 128-row tile). Flashbang therefore uses GEMV passes up to 16 rows (32 for
  outputs up to 4096 wide) and the MMA above (`qfn::Model::gemm`); Inkling uses the 32-row tiles for 9-32 rows
  (`ink::Model::gemm`: 12 streams of Q4 on a 3090 at 280 W, 284 -> 309 tok/s).
- The dense models use `k_few` up to 64 rows (`dn::Model::gemm`): q4_K and q6_K from 1 row, q2_K, iq3_s and iq4_xs from
  2, the other IQ types from 3. us for 17408 x 5120 on a 3090 at 300 W (`fbcu -d 1 -n 17408 -k 5120 -p few`, `gemv`,
  `mma32`, `mma`):

  | | few: 1 / 4 / 8 / 16 / 32 / 64 rows | GEMV: 1 / 4 / 8 | 32-row tiles: 16 / 32 | 128-row tiles: 64 |
  |---|---|---|---|---|
  | q4_K | 69 / 70 / 70 / 77 / 99 / 169 | 70 / 121 / 158 | 142 / 162 | 283 |
  | q6_K | 104 / 104 / 112 / 125 / 146 / 192 | 100 / 144 / 159 | 182 / 207 | 326 |
  | q2_K | 53 / 55 / 58 / 66 / 89 / 130 | 50 / 97 / 136 | 165 / 185 | 366 |
  | iq4_xs | 78 / 79 / 83 / 96 / 118 / 168 | 82 / 114 / 133 | 154 / 173 | 265 |
  | iq3_s | 82 / 83 / 86 / 102 / 120 / 173 | 81 / 114 / 133 | 138 / 145 | 267 |
  | iq3_xxs | 83 / 84 / 87 / 101 / 117 / 158 | 74 / 106 / 128 | 129 / 136 | 265 |
  | iq2_s | 91 / 93 / 95 / 109 / 133 / 175 | 67 / 101 / 122 | 138 / 146 | 293 |
  | iq2_xs | 81 / 82 / 85 / 93 / 118 / 168 | 62 / 97 / 118 | 137 / 143 | 286 |
  | iq2_xxs | 74 / 75 / 77 / 83 / 106 / 157 | 58 / 94 / 113 | 116 / 123 | 250 |
  | iq1_m | 67 / 68 / 69 / 84 / 103 / 154 | 57 / 92 / 111 | 135 / 148 | 305 |
  | iq1_s | 67 / 69 / 70 / 83 / 104 / 155 | 54 / 91 / 110 | 114 / 124 | 266 |
- GEMM is latency-bound: one 256-thread block per SM (128-row tiles), decode and MMA phases do not overlap. For full
  tiles, smaller tiles with two blocks per SM measured slower. For MoE groups of a few dozen rows they are faster:
  Inkling's prompt chunks give an expert 16 rows on average, and its grouped expert GEMM took 848 instead of 1405 us
  a call in 32-row tiles (a 3090 at 280 W, Q4's NVFP4 experts, 2K-token prompt).
- FP4 pays in prompt steps, not decoding: with a row or two an expert the weights' bandwidth is the limit. us for 288
  experts' 4096 x 4096 on an RTX 5090 (`fbcu -w nvfp4 -g 288 -n 4096 -k 4096 -m <rows> -p fp4`, `fp4x2`, and `-w q4_K -p mma`;
  2 s runs, the SM clock at about 1.2 GHz under the power cap):

  | rows an expert | 1 | 7 | 14 | 28 | 57 |
  |---|---|---|---|---|---|
  | NVFP4, one part | 1759 | 1847 | 2321 | 2467 | 2854 |
  | NVFP4, two parts | 1759 | 2382 | 2557 | 2801 | 4014 |
  | q4_K, int8 | | 2493 | 2682 | 2250 | 4093 |

## Standalone bench (`fbcu_bench.cpp`)

Build: `build.bat` (CUDA 12.9 + VS 2022; sm_86 and sm_120a with the FP4 kernels) -> `fbcu.exe`; Linux:
`./build.sh` (CUDA 12; `ARCH` adds targets, by default sm_120a with its FP4 kernels where the machine has such a GPU and nvcc
is 12.9 or newer). It verifies sampled outputs against an fp64 reference from the scalar decoders and the GPU's
own quantized activations, then times each path.

```
fbcu                          all formats, M = 1, 8, 512, N = K = 4096
fbcu -d 1 -m 1 -n 262144      weight streaming on device 1 (keep W larger than L2 for DRAM numbers)
fbcu -w q4_K,q6_K -m 4096     tensor-core GEMM
fbcu -p gemv -m 16            force a path: mma, mma32, gemv (8 rows per pass), few (up to 64 rows, K % 512 == 0), fp4, fp4x2
fbcu -g 288 -m 14             grouped, as MoE experts: 288 matrices by 14 rows each
```
