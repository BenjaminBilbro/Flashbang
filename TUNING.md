# Tuning Flashbang

How to measure Flashbang, what each tool shows, and how to change a kernel safely. RUNTIME.md explains the design.
Commands are Windows-style; on Linux use `rt/flashbang` and `rt/build.sh`.

## The loop

1. **Measure the thing you want faster**: whole runs (`--mode bench`, `tool/load.py`), where the time goes
   (`--trace` + `tool/trace.py`, the UI, `tool/nsys.py`), one kernel (`--mode kbench`, `tool/ncu.py`, `tool/sass.py`).
2. **Explain it from the data before changing anything.**
3. **Change one thing**, rebuild (`rt\build.bat`; `rt\build.bat all` after changing `cuda/fbcu.cu` or `src/`
   when the ISA objects should be rebuilt unconditionally).
4. **Check correctness**: goldens, an output-hash A/B, `tool\checks.bat`.
5. **Measure again** with the same command, settings and prompts.

## 1. Correctness

```
rt\flashbang.exe --mode test --golden <goldens>              teacher-forced, one step per case
rt\flashbang.exe --mode test --golden <goldens> --incr 1     prefill, then one decode step per golden token
rt\flashbang.exe --mode test --golden <goldens> --batch 5    all cases at once over the waves (the batched path)
rt\flashbang.exe --mode test --golden <long goldens> --incr 1        past 2051 tokens: QSA's sparse selection
rt\flashbang.exe --mode vision --image <file>      an image's embeddings to <file>.f32 (int32 width, height, RGB)
rt\flashbang.exe --mode image --image-model <package> --image <file>      a request's picture to <file>.ppm (below)
rt\flashbang.exe --mode dream --image-model <package> --image <file>      prompts' rows, and pictures from rows (below)
tool\checks.bat                                    unit checks (C++, CUDA, JS); cd fe && cargo test --release
```

- **Goldens** (`--golden`, a line per case: prompt length, golden length, ids) come from a reference implementation
  over the same weights: `python tool/oracle.py <package> <out.json> --server http://127.0.0.1:<port>` asks a
  llama-server running the same GGUF for greedy continuations of its prompts and writes `<out>.txt` for `--golden`;
  `--long <text file>` makes the long cases instead. Run all three modes; with attention or indexer changes also
  long goldens.
- **Reading misses**: each miss prints its logit gap. Gaps below about 0.3 are near-ties: int8 activation
  rounding amplifies 1-ulp differences, and which experts run on the CPU changes the rounding. A bug misses early,
  often, with large gaps.
- **Bit-identical A/B** (refactors, scheduling changes): fix everything that changes rounding or residency, then
  compare `total agreement` lines and `bench: output hash` between the old and new engine:

  ```
  copy %USERPROFILE%\.cache\flashbang\models\expert-stats.bin stats-a.bin      (a fresh copy for every run: runs update it)
  --stats stats-a.bin --promote 0 --preload wait --expert-mib 12000,12000 --split <fixed>
  --mode test | --incr 1 | --batch 5 | --mode bench --streams 1|4 --gen 64
  ```

  Use an empty `--config` file so neither run picks up UI settings. Release the previous engine's VRAM first.
  Snapshot restores split a prefill at another token, and bf16 state with MTP keeps the draft step's state in f32:
  both can flip near-ties, so keep snapshots out of A/B runs (bench does not save them) or use `--state-format f32`.
  How many copied, DFlash2 and dense models' drafts a step verifies follows measured step times, and the step's size its
  rounding: compare hashes with `--copy-drafts 0`, the dense models' with `--mtp 0` too.
- **Image models**: the file of `--mode image` is text, the width, height, steps, previews, seed and the prompt's token
  ids; `<file>.noise` (f32 latents `[h / 16][w / 16][128]`) replaces the seed's noise, so the picture compares with
  Diffusers' from the same noise and weights (FLUX 3 Klein Q4: PSNR 27 - 28 dB). It runs twice and prints the second
  run's time in the text encoder, the transformer and the decoder, and the longest piece, which is how long a kernel of
  the language model may wait. The same request gives the same picture, to the bit, whatever else runs. LoRAs:
  `--image-loras <file>`, the list the front end writes to `local/flashbang/loras.txt`; compare with Diffusers'
  picture after `W += strength * alpha / rank * B @ A` on its weights.
- **Residual view** (RUNTIME.md 2.8): the file of `--mode dream` has a line each for a prompt to encode (`enc <token ids>`: its
  projected rows, f32 `[rows][3072]`, go to the end of `<file>.ctx`) and for a picture from such rows (`pic <out.ppm> <w>
  <h> <steps> <from> <seed> <rows file> <first row> <rows>`; `from` above 0: the last picture goes on from that step's
  noise). With MOSS-Image (`rt/moss.h`): `enc <token ids>` appends the encoder's last rows before its norm, f32
  `[tokens][4096]`, to `<file>.rows` (what a map onto the 9B's rows is fitted to); `pic <out.ppm> <w> <h> <steps> <seed>
  <rows> <token ids>` paints the last `rows` of the tokens as Qwen3.5 9B's would be; `taps <out.ppm> <w> <h> <steps>
  <seed> <gain> <no_text> <file>` paints a file of a language model's rows (f32, the map's K each with `--dream-map`,
  else the 9B's 4096). Both with the LoRAs of `--image-loras`. The rows the maps are fitted on: `FB_DFLASH_DUMP=<file>`
  (the taps, RUNTIME.md 8) and, of a dense model, `FB_MIND_DUMP=<file>`, which appends every row of its last layer
  before the norm (int32 position, token and slot, then the f32 row) as it runs, e.g. over a file of prompts in `--mode
  bench`; of Mistral 5 Nano the same, each row its head's read before the norm.
- **Accuracy experiments**: formats are settings, e.g. `--mode test --kv-format e4m3` or `--state-format f16`.
- **API**: with a live front end, `python tool/check_chat.py` (OpenAI SDK: sampling, stops, usage, reasoning, a
  streamed tool loop). `python tool/check_session.py --model qfn --out <new folder> --expect-reuse` starts a front
  end of its own (port 11435, a copy of the config, its own stats and KV folder) for a growing tool session that
  checks snapshot reuse from DRAM and from disk. The API tools need `pip install openai aiohttp tokenizers jinja2`.

## 2. Throughput

```
python tool\load.py --n 16 --dump prompts.txt                     the load test's prompts, tokenized, for bench
rt\flashbang.exe --mode bench --streams 16 --gen 128 --prompts prompts.txt
python tool\load.py --n 16                                        the same through the HTTP API (front end running)
```

- **bench** serves `streams` sequences without a front end: a 16-token warm-up pass, then the measured pass. It
  prints aggregate tok/s, time to first token, per-stream decode rate, output hash, MTP acceptance, DRAM cache hit
  rates, process CPU, GPU lane naps and graph/event counts. `--prompt-len N` uses runs of golden tokens instead.
  Greedy unless `--temp T [--top-k K] [--top-p P]` (each request seeded by its id, so a sampled run repeats).
  `--late <file> [--late-at 10]` adds one prompt (the file's first line of ids) that many seconds into the measured
  pass and reports its time to first token and the streams' decode rate and token gaps before and during its prefill.
- **Close the dashboard** while measuring: it costs CPU and GPU, and the numbers drift.
- **GPU clocks**: a GPU that spends most of a step waiting on the CPU's experts can stay in a low P-state through the run
  (the 3090 beside a 4090 under GLM: 210 - 675 MHz, PCIe Gen2); "Prefer maximum performance" in the NVIDIA Control Panel
  did not change it. As administrator `nvidia-smi -i <gpu> -lgc 1695,2100` locks its SM clock (`-lmc 9751` the memory
  clock; `-rgc` and `-rmc` undo them): GLM Q2's one stream wrote code at 13.2 tok/s instead of 11.0 (no speculation)
  and llama.cpp's at 12.7 instead of 9.6. Note the clocks with every comparison.
- **Same prompts, warm caches**: expert residency follows the routing statistics, so different prompts hit the GPU
  cache differently. With `direct_io` there is no OS cache: a short cold run measures disk reads. Use
  `--preload wait` (warm) or `--preload off` (cold) for comparisons, not the default `background`.
- **Several stream counts** (1, 4, 16, 64): single-stream latency and loaded throughput respond to different things.

### 2.1 What moves throughput

- **Expert residency** (QFN): the share of routings resident on the GPU decides most of the throughput when experts
  do not all fit. It trades against slots, context (KV pages) and workspaces: everything else in VRAM comes out of
  the expert cache. Watch `expert_hit` in the stats and the startup residency line.
- **CPU experts**: give `expert_dram_mib` room for every CPU expert, or misses read from the file (about 0.7 ms a
  bundle from NVMe; `xreads` in the stats counts them): the CPU works on the cached experts meanwhile, but a layer
  waits for its last read. A prompt that comes while the background preload still fills the cache reads most of its
  experts that way: GLM Q2's 284 tokens took 11.4 s right after a start, about 6,800 bundle reads (57 GB at 5 GB/s,
  16 at once), against 5.9 s once the cache held every CPU expert. Larger quants (bigger experts) need proportionally
  more: QFN Q3 on two 24 GB GPUs leaves about 21 GiB of its 47 GiB of experts on the CPU side, and both prefill and
  decode slow down steadily as the cache shrinks below that. The default (-1) holds them all where the RAM allows, an
  auto snapshot cache making way (GLM Q2's 72.6 GiB on 128 GB). `cpu_domains` partitions the cache by NUMA node or L3.
- **A decoding layer's CPU leg** (QFN, the 35B): its wait sets the pace of one stream. Steps of up to `HOST_T` tokens
  get their routing and input rows from the route graph's own write into mapped staging (RUNTIME.md 3.3), not a d2h
  copy behind it (median 57 us from the route's end to the copy's); a few misses split over the workers in as many
  chunks as finish soonest; Q5_K and Q6_K run `mk_i8b`. Together, on one 3090 (5950X; the front end's chat
  completions, 512 tokens of writing tasks a stream, greedy, e4m3 KV, `--mtp 0 --dflash 0`, the mean of two rounds),
  QFN Q3 decoded 46.0 / 70.4 / 102.4 / 135.5 tok/s at 1 / 2 / 4 / 8 streams instead of 38.2 / 58.9 / 89.7 / 123.0, the
  35B Q4 108 / 191 / 307 / 425 instead of 88 / 168 / 300 / 426, and QFN Q3 one stream after a 128K prompt 34.9
  instead of 28.4. Idle workers that spun for 300 us before sleeping cost 5 - 10% of that (the busy cores' clocks,
  and the GPU lanes on their sibling hyperthreads).
- **DSF** (DeepSeek V4.1 Flash): its 134 GB of experts (8 - 10 MB bundles) exceed RAM and VRAM together, so the DRAM
  cache never holds every CPU expert and the routing statistics (`expert-stats-dsf.bin` beside the package, saved
  while serving and at the end of a bench) decide what the GPUs and the cache hold: a first start without them
  preloads arbitrary experts: on four RTX 5090s one stream of Q2 decoded 36 tok/s on a first start and 52 with the
  statistics of the runs before (95% of routings then on the GPUs), Q3 24.5 and 29.8. `expert_dram_mib -1` (the
  default) takes what the RAM available at the start allows; set a number to leave room for other programs. Its split
  may only fall at layers 8, 14, 20, 24, 28, 32 or 36 (the startup line says when the benchmark's was moved), so it
  runs on at most 8 GPUs. Long prompts run the decoder only near their end and their cache points (RUNTIME.md 2.3): a
  16K-token prompt's first token in 213 s instead of 343 s (`FB_DSF_FULL_PREFILL=1` runs every layer; same output
  hash; 4090 + 3090, 5950X, `--mode bench --streams 1 --gen 16 --promote 0 --preload wait`). Prefill is bound by the
  CPU experts: a 256-token step routes to nearly every expert of every layer, so each step streams most of the
  CPU-side experts from DRAM. The stats line's `prefill_s` is a 250 ms sample; time long prompts with bench's
  first-token time. One stream's token waits on a CPU leg in every layer (2-3 misses each): each miss splits over up
  to 16 workers in panel ranges (QFN's few misses split too), not the 4 equal chunks its widths allow, and Q2 decoded
  one stream at 12.0 tok/s instead of 8.2 (4090 + 3090, 5950X, chat completions of 3 x 300 tokens, greedy, `--mtp 0
  --preload wait`; the same goldens bit for bit); `trace.py layers --decode` shows the wait.
- **GLM** (GLM 5.3 Flash): two 24 GB GPUs hold about a quarter of its 12,960 experts (8.3 MB each in Q2) beside 160K
  of context, 3000 with DFlash2's 1.25 GiB and 3283 without, and decode finds 51% and 58% of its routings there. The
  hottest quarter by the saved statistics, fixed in advance, would catch 56%: the promotions (70 - 125 a second) add
  little. The CPU's experts set the pace of decode and of prompts. Q2_K and Q4_K run `mk_i8b` at every row count
  (`src/README.md`): a 1185-token prompt's first token after 12.3 s instead of 17.1 with the packed path (Q2, `--mode
  bench --streams 1 --gen 64 --mtp 0 --promote 0 --preload wait`). DFlash2 drafts for one stream by default
  (`mtp_streams` auto 1: the KDA states of more drafting slots would take the VRAM of experts): 14.6 tok/s writing code
  against 14.0 without; from two streams it does not draft, and the experts its VRAM would hold cost 4 - 6%.
- **Expert policy**: `cpu` (default) was fastest in the four cases below, so the others are only in the file and on the
  command line. Tokens a second in all, then seconds to the first token (4090 + 3090, 5950X, `--mode bench --gen 256
  --expert-preload-all 1 --preload wait --reserve-mib 2048,1024`, the 35B with `--expert-mib 4000` so that experts
  miss):

  | | Flash Next Q3, an 8103-token prompt | four of 1.2K | 35B Q4, an 8103-token prompt | four of 1.2K |
  |---|---|---|---|---|
  | `cpu` | 25.8, 6.7 s | 125.8, 3.1 s | 17.8, 10.3 s | 90.3, 5.6 s |
  | `upload` | 15.9, 12.7 s | 74.3, 7.4 s | 9.6, 22.2 s | 41.1, 13.0 s |
  | `hybrid` | 15.3, 12.6 s | 70.0, 7.5 s | 9.1, 22.1 s | 43.6, 13.1 s |
  | `hybrid`, `expert_upload_rows 4` | 23.2, 6.6 s | 106.2, 3.2 s | 15.2, 12.1 s | 60.4, 7.9 s |

  A machine with a slow CPU and a fast bus may differ: measure prefill and decode separately.
- **Layer split**: by default proportional to a startup GEMV benchmark (the slower stage sets the pace under load), with
  GLM's three dense layers, which have no experts, as 0.6 of a layer each (their GPU time at 64 streams in four waves on
  four RTX PRO 6000s).
  `split` overrides it; `trace.py steps` shows each GPU's busy time per step. The automatic split moves layers only
  where the model would not fit otherwise (RUNTIME.md 6.1). It is a per-model setting (RUNTIME.md 10): the best split
  follows the model's layers and, for QFN, its expert cache. Sweep it at 1 and 16 streams, and pin it per model for
  repeatable runs (the automatic one can move by a layer or two between starts).
- **Waves**: two per GPU when CPU legs leave gaps, one otherwise. QFN decides while it runs with `waves` 0 (RUNTIME.md 5): its
  decoding streams share one per GPU while the CPU computes few of their experts. Prose through the front end (`tool/bench_api.py
  --prose`, 160K context, KV in e4m3, 8 slots, 512 greedy tokens, the 3090 at 300 W), tok/s a stream at 1 / 2 / 4 / 8 streams:

  | | GPU share | auto | one per GPU | two per GPU |
  |---|---|---|---|---|
  | 35B Q4, 3090 | 99% | 122 / 108 / 81 / 48 | 125 / 110 / 82 / 49 | 122 / 79 / 62 / 44 |
  | the same, `expert_mib 8000` | 95% | 99 / 77 / 58 / 41 | 97 / 80 / 59 / 38 | 96 / 66 / 55 / 41 |
  | the same, `expert_mib 5000` | 89% | 77 / 61 / 46 / 33 | 76 / 64 / 42 / 25 | 74 / 57 / 46 / 32 |
  | 35B Q4, 4090 | 99% | 137 / 117 / 100 / 72 | 132 / 120 / 103 / 75 | 135 / 86 / 76 / 62 |
  | Flash Next Q3, 4090 + 3090 | 99% | 103 / 93 / 72 / 52 | 104 / 97 / 74 / 53 | 102 / 92 / 55 / 41 |
  | Flash Next Q3, 3090 | 88% | 53 / 39 / 29 / 20 | 56 / 41 / 28 / 16 | 56 / 40 / 29 / 20 |

  The fixed `--waves 1` (2 on two GPUs) saves the second waves' workspaces, but a long prompt then holds up the streams beside it
  (22K tokens beside 4 streams: each keeps 5 tok/s instead of 12.5). DSF has four in all, for one stream: on four 4090s (Q2),
  four waves decode one stream at 9.0 tok/s and eight at 7.3 (each wave's workspaces cost resident experts), while
  eight carry 8 streams at 54 tok/s and four at 39 (32 streams: 133 and 127). `--waves 8` there for parallel agents;
  on two GPUs four beat two at 8 streams (14 and 9 tok/s) and tie at one. On four 5090s (32 GB) four beat eight at
  every count: Q2 175 / 335 tok/s at 8 / 32 streams against 121 / 248, Q3 99 / 148 against 58 / 44. More waves add weight reads; a count that
  is not a multiple of the GPUs convoys. `stage0_waves` bounds how many enter the first GPU at once. Sweep both on
  new hardware.
- **Context and KV cache**: where every expert is resident they cost nothing; where some run on the CPU, each KV page takes
  resident experts. Flash Next Q3 on a 4090 + 3090 with the automatic sizes (128K tokens of context) against 32K and 1536
  tokens a stream, tok/s in all at 1 / 4 / 16 streams: 57 / 108 / 138 against 61 / 120 / 158 (`--mode bench --gen 256
  --preload wait`, prompts of about 1.2K tokens, the mean of two runs; `reserve_mib` differs too). With short prompts
  `--context 32768` gets that back.
- **MTP**: drafts pay while the GPUs have slack (light load) and cost VRAM (the layer, the draft head, second state
  buffers). `mtp_streams` sets the cutoff; `--mtp 0` for throughput-only serving. A dense model drafts at every load
  by default (64): with the 32-row tiles below its verify rows are cheap. The 9B Q3 on a 4090 + 3090 (`bench --gen
  256`, tok/s a stream) with a cutoff of 6 against 64: the same up to 4 streams, then 79.8 / 60.6 / 48.1 against
  100.1 / 77.0 / 55.1 at 8 / 16 / 32. A power-capped GPU, whose GEMV is compute bound, may do better with a lower
  cutoff: measure 4, 8 and 16 streams and pin `mtp_streams` in the model's section. Inkling drafts at every load too
  (its DSpark drafts still run only while they pay): Q4 on a 4090 + 3090 through the front end (`tool/bench_api.py`,
  coding prompts of about 1.6K tokens, 512 tokens greedy, 32 slots, 576 KV pages, tok/s while every stream decodes)
  with a cutoff of 8 against 64: 470 / 571 against 533 / 575 at 16 / 32 streams; `bench --streams 16 --gen 256`
  (auto slots) 22.7 against 24.4 tok/s a stream. `mtp_depth` 2-4 chains more drafts
  a step, up to 3 by default with the 27B, whose rows are cheap (Dense GEMM below), while at most 8 streams run. Its Q4
  on a 3090 at 300 W (through the front end, 160K context, KV in e4m3, 8 slots, no vision, 512 greedy tokens), tok/s a
  stream at 1 / 2 / 4 / 8 streams:

  | `mtp_depth` | code | prose |
  |---|---|---|
  | 1 | 62.6 / 59.6 / 55.6 / 45.8 | 62.4 / 60.9 / 58.0 / 51.2 |
  | 2 | 78.4 / 74.0 / 65.5 / 50.2 | 69.6 / 66.1 / 61.3 / 48.7 |
  | 3 | 84.6 / 77.4 / 71.4 / 52.5 | 73.2 / 67.7 / 63.4 / 48.5 |

  4 was no faster than 3 on prose. At 16 streams (`bench --slots 16 --gen 256`, 32K context) depth 3 ran prose at 30.1
  against 37.2 and code at 16.5 against 16.3 (with its long prompts' processing). The 9B Q4's steps are too short for the
  chain's passes to pay on prose (`bench --gen 256`, 1 / 4 / 8 / 16 streams): 153 / 139 / 114 / 78 at depth 3 against 167
  / 142 / 123 / 96 at 1, code 170 / 113 / 74 / 47 against 153 / 105 / 72 / 47. Until
  its copies became kernels (graphs replay kernels only) the chain ran on stale rows (65% of its drafts kept, against
  85% after): QFN Q3 on a 4090 + 3090, one stream, greedy, `bench --streams 1 --gen 1024 --preload wait` over the
  goldens, two runs each: depth 1 92 / 104 tok/s, 2 115 / 118, 3 129 / 133, 4 133 / 132; at 8 streams (`--gen 512`)
  depth 1 247 / 231 tok/s aggregate and depth 3 225 / 218 (its state buffers and draft embeddings cost resident
  experts, its rows verify drafts that do not pay under load). Older numbers (4x RTX 4090, before the fix): 123.5
  tok/s fell to 117-119.
  The 35B's MTP layer of December 7 (Qwen's "Update MTP weights (1207)") drafts better after the first: its packages name 3
  drafts a step, the default while one stream runs. Q4 on a 3090 at 300 W (through the front end, 160K context, 8 slots, 512
  greedy tokens, the n-gram table in RAM), tok/s a stream at 1 / 2 / 4 / 8 streams:

  | `mtp_depth`, `mtp_chain_streams` | code | prose |
  |---|---|---|
  | 1, 1 | 126.2 / 96.5 / 68.9 / 42.1 | 124.0 / 108.9 / 80.8 / 49.0 |
  | 3, 1 (the default) | 144.3 / 90.2 / 66.4 / 42.1 | 122.4 / 108.7 / 80.3 / 47.9 |
  | 3, 4 | 139.2 / 100.1 / 65.8 / 42.1 | 120.5 / 97.6 / 59.4 / 47.3 |
  | no drafts (`mtp 0`, `copy_drafts 0`) | 75.9 / 67.1 / 55.2 / 40.2 | 92.1 / 86.3 / 75.5 / 56.0 |

  For 2 streams of code set `mtp_depth 3` (the auto `mtp_chain_streams` is 4 then). Below 14000 MiB of VRAM the default is
  1: with 9000 one stream of code gains 5% and prose loses 8% (`misc/qwen-4-35b-a3b-q4-3090.md`).
  Only QFN's first `mtp_chain_streams` slots keep a state buffer per chained draft (a dense model's none), and a step runs
  the chain only for sequences that may verify it. The 27B Q4 through the front end (`tool/bench_api.py`: coding prompts
  of about 1.3K tokens, 512 tokens greedy, automatic sizes, the 3090 at 300 W), tok/s a stream at 1 / 4 / 8 streams: on
  a 4090 + 3090 102 / 89 / 84 with the defaults and 136 / 114 / 88 with DFlash2 (90 / 68 / 61 at depth 3 before `k_few`),
  on the 4090 alone 106 / 100 / 83 and 136 / 122 / 95 (DFlash2's 8 streams with `slots 8`, `vision 0` and a 64K context:
  with the automatic sizes 5 slots fit). QFN Q3 on both the same way (`waves 2`, its split and limits pinned, the 3090 at
  280 W), tok/s in all at 1 / 2 / 4 / 8 / 16 / 32 streams: depth 1 93 / 144 / 221 / 303 / 346 / 386, depth 3 119 / 168 /
  246 / 301 / 327 / 360 (its draft embeddings cost resident experts).
  Mistral 5 Nano Q2 on a 4090 + 3090 (`bench --gen 256 --preload wait` over the short goldens, greedy, `--split 23`,
  every expert resident), tok/s in all at 1 / 2 / 3 / 4 streams:

  | drafts | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|
  | none (`mtp 0`) | 92 | 175 | 237 | 305 |
  | `mtp_depth 1` | 124 - 126 (73% kept) | 175 | | 282 |
  | `mtp_depth 2` | 126 | 181 | | 292 |
  | `mtp_depth 3` | 134 - 137 (66% kept) | 188 | 221 | 294 |

  (`mtp_streams` 3 or 4 where it drafts at 3 or 4 streams.) Two waves keep both GPUs busy from 2 streams on, and a verify
  row reads its own 10 experts a block, so the auto `mtp_streams` is 2 (3 and 4 streams then run as without drafts) and
  the depth 3. `mtp_min_p` moved one stream's 256 tokens more through the text the drafts' rounding changes than through
  the chain (0.3 125, 0.5 134 - 137, 0.7 147, 0.8 127, 0.9 126; two streams 0.5 188, 0.7 187): it stays 0.5.
  `mtp_q8` / `mtp_head_q4` cut the MTP pass about a fifth (0.72 -> 0.57 ms on a 3090, one row) without changing the
  output; the Q4_0 head may draft slightly worse.
- **Dense GEMM** (the 27B, the 9B; `rt/dense.h` `gemm`): `k_few` up to 64 rows (`cu_few`: from 1 row for q4_K and q6_K,
  2 for q2_K, iq3_s and iq4_xs, 3 for the other IQ types), 128-row MMA tiles above; types it does not take in GEMVs up
  to 4 rows and 32-row tiles up to 32. ms a step of the 27B on a 3090 at 300 W, against the GEMV and the 32-row tiles
  alone (`bench --mtp 0 --copy-drafts 0 --gen 128`, short prompts, 32K context, KV in e4m3):

  | rows | Q2 | Q3 | Q4 |
  |---|---|---|---|
  | 1 | 20.2 / 20.5 | 22.0 / 22.2 | 24.8 / 25.3 |
  | 2 | 24.2 / 24.7 | 25.4 / 26.3 | 25.1 / 29.2 |
  | 4 | 27.2 / 33.4 | 27.3 / 35.1 | 25.7 / 40.7 |
  | 8 | 29.5 / 42.4 | 29.4 / 43.5 | 28.0 / 47.8 |
  | 16 | 37.0 / 48.1 | 37.6 / 49.3 | 33.6 / 54.3 |
  | 32 | 52.4 / 60.2 | 52.1 / 61.7 | 48.1 / 71.4 |

  With `k_few` from 1 row also for the types that tie the GEMV in `fbcu` (q2_K, iq3_s, iq4_xs) a step of one row took 4 to
  7% longer.
- **DSpark** (DSF): `tool/dspark_ref.py` over a dump of six greedy chats (Q2 target, Unsloth's MXFP4 drafter):
  the first draft stands 71% of the time, a whole block keeps 2.1 of 5, and the confidence head is calibrated (its
  chances 0.77 / 0.55 / 0.38 / 0.26 / 0.18 against 0.71 / 0.53 / 0.39 / 0.28 / 0.20 measured). What a block buys
  depends on what its rows cost (RUNTIME.md 5: the verify length follows a fit of step time on rows). On a 4090 +
  3090 with Q2's experts beyond the RAM (misses read NVMe) a verified row cost about a third of a step and the draft
  pass (three blocks with their CPU legs, 1 GiB of their experts on the GPU) about a tenth: before the finer CPU
  legs above, one stream went from 8.2 to 9.6 tok/s with drafts; after them 12.0 without and 11.7 with
  (`--preload wait`, 3 x 300 tokens). sirfyyn's Q2_K drafter (the packages', 5.2 GB against 8.0) keeps 2.62 tokens a
  step against 2.67 over the same dump; in the engine 92 of its experts fit the 1 GiB instead of 57, its DRAM copy
  takes 4.2 GiB instead of 6.7, and one stream ran 12.2 tok/s against 12.4.
  With VRAM to spare, give the drafter all of its experts: on four RTX 5090s (Q3, 82% of routings on the GPUs) one
  stream ran 29 - 34 tok/s without drafts at the default `mtp_expert_mib 1024` (292 of its 384 experts on the CPU,
  the draft pass too dear for the gate) and 43 - 49 tok/s with `mtp_expert_mib -1` once drafting turned on (about
  34 drafts a second, half standing). Under load the gate keeps drafts off either way.
- **DSpark** (Inkling): the packages' drafter (the original, Unsloth's Q8_0 GGUF) against two retrained ones, intuit's
  (`intuit/Inkling-2-Mini-dspark`, revision `826a1be5`) and algr-net's fine-tune of it for long contexts
  (`algr-net/Inkling-2-Mini-dspark-long-algr`, `10978b0f`), each converted by `tool/dspark_pack.py` (which makes the
  original into Unsloth's GGUF but a few `ctx_mix` values within an ulp). Q4 on a 4090 + 3090 through the front end (160K
  context, `--kv-format e4m3 --slots 8 --vision 0`; code and stories `tool/bench_api.py`, 512 greedy tokens, 6 rounds, 2 at 4
  streams; thinking: 6 coding prompts, 1536 tokens at the default sampling with a seed; then three prompts of about 24K tokens,
  384 greedy tokens each, the mean of their rates), tok/s a stream, two passes in opposite order:

  | drafter | code, 1 stream | code, 4 | stories | thinking | after 24K tokens |
  |---|---|---|---|---|---|
  | the packages' | 170.4 / 163.1 | 92.0 / 87.9 | 138.9 / 138.7 | 232.1 / 230.1 | 138.7 / 142.3 |
  | intuit's | 170.4 / 153.1 | 87.5 / 79.5 | 152.8 / 148.7 | 206.9 / 207.0 | 133.0 / 128.7 |
  | algr-net's | 158.1 | 87.1 | 146.9 | 194.3 | 130.3 |

  Intuit's was faster on stories alone; thinking ran slower on each of the six prompts.
- **DFlash2** (`dflash`; on by default for Flash Next, and for the 35B while Residual view is on). The 35B's: `tool/dflash_ref.py` over a dump of one greedy coding prompt (Q2, 128 blocks): the
  engine's drafts are the reference's up to the first difference in 99% of blocks for the first and 88% for all seven
  (their probabilities within 0.008 on average), and the sequence keeps 3.7 of each block's 7, the same with the bf16
  drafter as with the packages' Q8_0. A draft pass costs about 1.1 ms on a 4090 (Nsight: the lm head's candidates
  0.38, the block attention 26 us a layer). One stream through the front end on a 4090 (6 coding prompts x 512
  greedy tokens after 3 warm-up requests, `expert_preload_all`; `vram_limit_mib` the footprint less 780 MiB, the GPU's
  use then 30 - 90 MiB under the footprint; 8 GB: context 16K, 4 slots, no vision; 10: 32K, 4, none; 12: 32K, 8,
  none; 16: 64K, 8, vision; 20: 128K, 16, vision), DFlash2 at `mtp_min_p 0.2` against MTP's best of depth 1 and 2, tok/s:

  | VRAM | Q2 | Q3 | Q4 |
  |---|---|---|---|
  | 8 GB | 124 / 96 | 84 / 70 | 68 / 60 |
  | 10 GB | 158 / 113 | 110 / 85 | 85 / 72 |
  | 12 GB | 183 / 136 | 127 / 97 | 98 / 81 |
  | 16 GB | 239 / 162 | 159 / 114 | 123 / 96 |
  | 20 GB | 259 / 197 | 180 / 130 | 139 / 107 |

  (DFlash2 the mean of two runs; a run varies about 4%.) `mtp_min_p` 0.3 was within that, 0.1 and 0.5 8% slower
  (10 GB Q2), and `mtp_depth 4` no faster than 7. Prose is another matter (`bench`, Q2 on the 4090 alone, 6 stories x
  512 tokens): MTP depth 1 187 tok/s, depth 2 180, DFlash2 at `mtp_min_p` 0.1 / 0.2 / 0.3 / 0.5 174 / 174 / 164 / 154.
  So is sampling: with thinking on and the card's sampling (temperature 1.0; the same front-end runs, up to 4096
  tokens, about three quarters of them thinking) MTP depth 1 was faster overall, 56.1 / 94.5 / 169.7 tok/s against
  DFlash2's 54.2 / 87.4 / 137.0 (8 GB Q4, 12 GB Q3, 20 GB Q2); DFlash2 still led on the answers (code), 58.3 / 98.0 /
  202.6 against 56.9 / 95.0 / 181.2.
  The 27B's (`tool/dflash_ref.py` over a dump of 44 blocks: the engine's drafts are the reference's in all of them for the
  first and 84% for all seven, 2.4 of 7 kept): the Q4 on one RTX 3090 at 300 W (through the front end, 160K context, KV in
  e4m3, 8 slots, no vision, 512 greedy tokens; `misc/qwen-3.8-27b-q4-3090.md`), tok/s a stream at 1 / 2 / 4 / 8 streams: code
  104.0 / 93.9 / 77.0 / 53.4 against MTP's (depth 3) 85.2 / 80.5 / 69.4 / 51.3, prose 71.9 / 69.2 / 60.7 / 46.7 against 72.3 /
  69.9 / 62.1 / 49.0. On code `mtp_min_p` 0.05 to 0.3 was within noise at 1 and 4 streams; at 8, 0.1 ran 53.7 and 0.2 55.5.
  Choosing its drafts by the measured time of each row count ran 8 streams 11% faster than a line (a + b rows) did, and
  within noise at 1 and 4 (before `k_few`).
  Flash Next's (`tool/dflash_ref.py` over dumps of the Q3 with `--waves 1`: in 141 blocks of greedy code the engine's drafts are
  the reference's in all of them for the first and 95% for all seven; 3.6 of 7 kept, thinking 2.0, stories 1.2) is faster than its
  MTP layer at `mtp_depth 3` on each of them. The Q3 through the front end on a 4090 + 3090 with the settings of
  `misc/timing-charts.md`, tok/s a stream: code 132.1 / 107.2 / 67.0 / 37.7 against 111.6 / 89.6 / 60.4 / 38.8 at 1 / 2 / 4 / 8
  streams; stories 113.1 / 72.7 against 104.4 / 67.5 at 1 / 4; one stream of code with thinking on and the default sampling (6 x
  1536 tokens) 83.9 against 79.4. On the 3090 alone (300 W, 128K context, KV in e4m3, 8 slots, no vision) one stream of code ran
  at 55.3 against 45.5 with MTP at depth 1 (its default), 8 streams at 12.8 against 13.1. With the default context, slots, KV and
  vision and `--vram-limit-mib` 7400 / 11300 / 15300 on it, one stream of code ran at 21.7 / 23.9 / 35.1 against 16.4 / 19.3 / 30.9
  and 4 at 8.3 / 10.4 / 15.9 against 7.6 / 10.0 / 14.9 (one run each; at 7400 there were 2 slots, and the engine took 8522 and
  9040 MiB), so it is the default at every size. Prompts read about 5% slower with it: three of 20K tokens on the 3090 (160K context)
  took 72.4 / 79.7 / 74.5 s against 68.9 / 75.4 / 71.3. `mtp_min_p` 0.1 and 0.35 were 3% slower than 0.2 on two GPUs, within noise.
  san-digital's fine-tune of it (for blocks of 16) kept as many of 7 drafts on code (3.62 against 3.58) and thinking (1.94, 1.96),
  fewer on stories (1.02, 1.20).
  Its chain slots (`mtp_chain_streams`) cost resident experts at every load and pay only while at most that many
  streams run. The Q3 on the 3090 alone (300 W, KV in e4m3, no vision, a 16K context and a slot a stream; the method of
  `misc/qwen-3.8-flash-next-q3-3090-strata.md`), tok/s for all streams start to finish, prose / code, with 4 chain slots
  against 1: 2 streams 85.3 / 50.9 against 82.1 / 45.2, 4 streams 113.0 / 55.5 against 111.3 / 54.4, 8 streams 140.2 /
  54.1 against 146.4 / 57.4 (5574 experts resident against 6123), 16 streams 139.6 / 45.2 against 147.6 / 49.8 (4043
  against 4586; without drafts 185.3 / 57.8). With 2, which chain both of 2 streams as 4 do, 2 streams ran 83.1 / 47.8
  and 4 chain slots 83.9 / 47.8 in the same session; 8 streams 138.9 / 51.4 and 16 streams 138.8 / 45.7 (5952 and 4415
  experts), within the runs' spread of 4 and 1 (the same 8 streams with 4 ran 134.2 and 140.2 in two sessions). The
  third and fourth chain slots gained within noise at 4 streams and took about 370 resident experts (760 MiB), so the auto
  value with DFlash2 is 2.
- **Copied drafts** (`copy_drafts`, Flash Next and the 35B, with MTP): one stream, `bench --streams 1 --gen 512
  --preload wait --promote 0` (greedy, thinking off) over 6 prompts of about 1.3K tokens (`tool/coding_prompts.py`: a
  source excerpt and a task, either the complete updated code, edits, or new code beside it), each prompt with
  `copy_drafts` 0 then 7 on an idle machine; the mean decode rate, tok/s:

  | | edits | new code |
  |---|---|---|
  | 35B Q4, 4090, `--expert-mib 7000` | 41.1 / 66.1 | 39.8 / 39.9 |
  | 35B Q2, 4090, every expert resident | 207 / 383 | 198 / 210 |
  | 35B Q4, 4090 + 3090, every expert resident | 167 / 320 | 161 / 168 |
  | Flash Next Q3, 4090 + 3090 | 51.7 / 75.2 | 62.8 / 60.4 |

  On edits 78 - 100% of the copied drafts stood (most runs over 90%); on new code few are copied. While copies
  replaced MTP's draft whenever their chances summed higher, the CPU-bound 35B lost 1% on new code (39.4) and gained
  less on edits (63.1): rows that cost 12 ms on top of a 24 ms step made a 90% MTP draft worth more than three weaker
  copies, hence the choice by tokens a millisecond. At 8 streams (the 35B Q4 on both GPUs, `--streams 8 --gen 256`) copies replace MTP's drafts one for
  one and gain little (code 49.0 / 51.4 / 51.4 / 51.9, edits 51.5 / 51.8 / 52.8 / 53.4 tok/s a stream, copy 0 / 7
  twice). Each chain slot's buffers cost resident experts: Flash Next with four (`mtp_chain_streams 4`, 1.37 GiB, 723
  fewer experts, 87.9% of routings on the GPUs against 89.6%) wrote new code at 56.1 tok/s and edits at 68.3, and
  `copy_drafts 0` capped to the same VRAM ran 56.6; hence one chain slot by default with MTP depth 1 (the table's
  Flash Next row).

  The table's copies were calibrated from verified drafts alone. Calibrating from every step's samples (the drafter's
  first draft and the copies found, verified or not), each count fading 1% a step toward the prior, ran within noise
  of it, 0.8.2 / 0.8.3 interleaved in one session: the CPU-bound 35B edits 65.7 / 66.1, new code 39.8 / 40.0 (238
  copies, 52% standing, against 374 and 70%); Flash Next edits 76.3 / 75.8, new code 60.3 / 59.7; two streams, the
  35B on both GPUs editing 140 / 143 (four runs; single runs varied 5 - 8%), the CPU-bound 35B 33.4 / 33.0 (edits)
  and 31.7 / 32.0 (new code). Single runs of the CPU-bound configurations vary up to 10%: repeat any that stands
  out. Started wrong on purpose, every bin and index as if 104 verifications (the most a count holds) had said 5%,
  edits ran 43.2 tok/s over 512 tokens (MTP alone 41, calibrated 66.4) and 49.1 over 1024 (72.2), the second 512 at
  53 - 61; said 99%, new code ran 36.8 against 40.0, its copies standing 26%. With counts halving past 200 instead of
  fading, a 5% start (from 200) was still at MTP's rate after 512 tokens (40 - 46 tok/s): a count no step updates
  never changed.
- **Prefill**: a chunk of 256 tokens touches most experts of a layer, so where many of them are on the CPU (Flash Next)
  single-stream prefill is bound by the CPU experts under the cpu policy. With all or nearly all on the GPU (the 35B on a
  24 GB card) it is the GPU's kernels: the experts' weights, read once a chunk and layer however few rows each has (a
  traced chunk of the 35B Q3 used 143 of 256 experts a layer, half of them for 4 rows or fewer), then the GDN mixers.
  `trace.py layers --prefill` shows which. `prefill_budget` caps prompt tokens beside decode tokens; lowering it tends to
  hurt.
- **Prefill beside decoding streams**: decoding work goes first in the CPU pool, prompts get waves of their own
  (RUNTIME.md 4, 5) and a GPU keeps at most `prefill_kernels` of a prompt's kernels in flight, so a long prompt does
  not set every stream's pace. With most experts resident the GPU is what they share: QFN Q2 on a 4090 + 3090, 20
  streams and a 7.7k-token prompt arriving (`bench --streams 20 --gen 600 --late <file> --late-at 5`), the streams'
  token gaps during the prefill were p50 / p90 171 / 277 ms with no limit (0), 56 / 117 at 4, 48 / 90 at 2 and
  44 / 71 at 1 (46 / 50 before it), and the prompt's first token came after 9.7, 17.5, 22.9 and 26.6 s. With more
  experts on the CPU it is the CPU: while a prompt's CPU expert items run on other cores, decode's run several times
  slower. `prefill_workers` trades prompt speed for decode speed there; the last workers share the last L3, so a
  CCD's worth of them keeps the prompt on one CCD.
  Prompt routings also pull the residency their way, and decode's hit rate takes a while to recover afterwards.
- **GPU lane polling**: `poll_spin_us` / `poll_max_us`. Napping sooner saves CPU but costs throughput (waking a
  thread takes tens of µs on Windows). A lane sees few completions while a stage runs (only jobs something waits on
  have events), so the spin should outlast a stage: a short one costs a dense model several percent at one stream,
  and the default 5000 costs about a core.
- **Display GPU**: `reserve_mib` leaves headroom for the display and CUDA graph/driver allocations (see 3.3); the
  default keeps 1 GiB free on a GPU with a display, beside its graphs' share and 1 GiB for the driver.
- **Graph headroom**: a GPU whose expert cache fills its cap keeps only its `reserve_mib` for CUDA graphs, which must
  leave 128 MiB free; the default counts them by layers, waves, `graphs` and the MTP chain. The log's `graphs: GPUn ... observed
  growth` line shows what they took (QFN's last GPU with 4 waves and `graphs 16`: about 600 MiB); `admission sealed
  (VRAM limited)` means the reserve was too small. Beyond the graphs, 0.9 - 1.1 GiB go to the driver and the kernels
  (the 35B on a 4090 under Windows). Beside an image model a set reserve counts only where it is more than the
  default. Every graph variant counts: a second route graph a shape (the CPU leg's staging) took the 35B Q4 on one
  3090 from 1642 graphs to 2189, the larger shapes then ran 23,978 direct launches (bench's `direct fallbacks`), and
  32 streams decoded 392 tok/s instead of 443.

## 3. Where the time goes

### 3.1 Telemetry

Every job is a span on its lane (GPU streams, CPU and IO workers, the conductor, the waves), on one clock.

- **The UI** (Dashboard): the load strip (share of all compute by job family per 0.5 s), the timeline (every span;
  space or double-click pauses; QFN's expert misses and promotions as marks; "full width" spans the page, the column
  of cards beside it under it), the KV page table, the status panel
  (tok/s, expert misses and promotions a second, NVML metrics). `curl -X POST http://127.0.0.1:11434/snapshot` records a
  second to `snap\snap-<time>.csv`.
- **A whole run**: `--trace run.csv` with any mode writes every span plus `#step`, `#seq`, `#stats` and `#mem`
  records.

```
python tool\trace.py summary run.csv           lane busy %, job kinds (count, total, p50/p90/p99), longest spans
python tool\trace.py steps run.csv --n 40      per step: wave, tokens, each GPU's span and busy time
python tool\trace.py layers run.csv --decode   per layer: mean job time per kind, the GPU's wait for the CPU leg
python tool\trace.py kinds run.csv             duration percentiles per kind and lane group
python tool\trace.py perfetto run.csv out.json for https://ui.perfetto.dev
```

`--from S --to S` limits any of these; the same commands read UI snapshots. GPU spans are intervals between events,
including launch gaps; they are not kernel execution time (Nsight separates those). Every GPU job records an end event;
its span starts at its submission, the previous job's end on its stream or its other-stream inputs' ends, whichever is
last. So a copy's span includes its wait in the driver, except a handoff's between GPUs (`residual`): that starts as long
before its end as its size takes at the pace of the fastest one or weight upload on the stream.

### 3.2 Nsight Systems

```
python tool\nsys.py --streams 16 --gen 64 --prompts prompts.txt
python tool\nsys_cpu.py prof\nsys-bench.sqlite        CPU samples by thread group (the lanes are named threads)
```

The wrapper runs bench under `nsys profile` with CUDA, NVTX (one range per job), CPU sampling and (on Linux) OS
runtime tracing, with `--cuda-graph-trace=node` (kernels inside graphs) and frequent CUPTI flushes (the lanes poll
events constantly). The Nsight tools must suit the driver; `NSYS=` / `NCU=` select an installation. On Windows, CPU
samples need an administrator prompt.

### 3.3 VRAM paging (Windows)

Symptom: single jobs taking tens of milliseconds while the GPU shows full utilization. Cause: on the display GPU,
other programs push the process past its VRAM and WDDM pages allocations to system memory. Check:
`powershell -ExecutionPolicy Bypass -File tool\gpumem.ps1` (shared usage beyond the pinned buffers means it
happened). Fix: more `reserve_mib`. The 35B Q4 on a 4090 with the display, one stream, beside a program that writes 700
MiB of the GPU 60 times a second: with 540 MiB free after startup 40 tok/s and a pause of 15.6 s, with 1.6 GiB (the
default) 121 and 0.07 s; beside 1000 MiB 37 and 15.6 s against 110 and 0.1 s.

## 4. One kernel at a time

### 4.1 kbench

```
rt\flashbang.exe --mode kbench --op list                     the ops
rt\flashbang.exe --mode kbench --op attn,gdn --T 1,8,256     median and min of 20 reps (--reps), weight GB/s
```

Real weights (layer 0's GDN, layer 3's attention, the lm head) with random activations; ops that modify state get
it restored. `--pos` sets the attention context (2048), `--json out.jsonl` appends results. On Windows a kernel launch
costs about 10 µs; decode-sized steps run as CUDA graphs in the engine, so use `--graph 1` for T <= 16. Repeated runs
keep one layer's weights in L2 (72 MB on a 4090), which the engine never does: `--cold 1` (with `--graph 1`) evicts L2
before each run and subtracts the evictions' time, so the weights come from DRAM. Add an op to the table in
`rt/kbench.h` to benchmark it (QFN only).

### 4.2 sass.py and ncu.py

```
python tool\sass.py --list                     every kernel: registers, shared, local (spill) bytes
python tool\sass.py k_attn [--count]           its SASS, or its instruction mix
python tool\ncu.py attn --T 256                SOL, occupancy, memory tables, warp stalls for one kbench op
```

`sass.py` reads `build\ops.obj` and `build\fbcu_rt.obj`. `ncu.py` profiles only the kernels inside kbench's NVTX
range for that op; GPU counters need administrator rights or the driver's "allow all users" counter setting.

### 4.3 CPU kernels

- The CPU experts run fbop's int8 kernels (`src/`) through `rt/cpugemm.h`. `FB_CPU_ISA=avx2|avx512|avx512-vnni`
  caps the selection for comparisons; `FB_CPU_DISPATCH=rows` uses AVX2 for small calls on VNNI CPUs.
- `src\fbop.exe` (`src\build.bat`) verifies and times every kernel per format and ISA; QFN's expert shapes are gate/up
  `-n 640 -k 2560` and down `-n 2560 -k 640` at 1-16 rows. `fbop --profile 2 ...` writes a sampling profile with
  annotated disassembly to `prof\<kernel>.txt`.
- Linux: `FB_PROF=/tmp/prof.txt ./flashbang --mode bench ...` samples every engine thread in the timed phase.
- Workers run on one hyperthread per core, everything else on the rest (the startup line lists both).
- On Linux with `numa_balancing`, page migrations can cost several percent in the caches; the engine sets a local
  memory policy for them (`fio::mem_local`).

## 5. Changing a kernel

Edit `rt/ops.cu` or `cuda/fbcu.cu`, stop the engine (the build cannot link while it runs), rebuild, then:
kbench for the op, goldens in three modes, and a fixed-residency output-hash A/B against the previous executable
(keep a copy). Kernels used inside CUDA graphs must launch through `cu_launch` (`cuda/launch.h`) so graph capture
sees them.

## 6. Metrics

Stats, every 250 ms (UI status panel, `#stats` in traces):

| field | meaning |
|---|---|
| `steps_s`, `step_ms` | steps per second, mean step latency |
| `tok_s` | tokens processed per second |
| `gen_s` | output tokens delivered per second, including accepted MTP drafts |
| `prefill_s` | prompt tokens per second |
| `hop_gpu_cpu_us`, `hop_cpu_gpu_us` | dependency hops between GPU lanes and the CPU pool |
| `expert_hit` | % of routings resident on the GPU |
| `promoted` | expert promotions so far |
| `active`, `queued`, `slots` | sequences running, waiting, and the slot count |
| `drafts_s`, `mtp_accept` | MTP drafts per second and % kept |

The startup log reports the GEMV benchmark and the split it implies, expert residency and hit share, load and
upload rates, KV pages and graph preparation.
