# Changelog

All notable changes to Flashbang are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a minor version may change
settings, packages or the engine protocol.

## [Unreleased]

### Changed

- Loop story asks for stories with a plot and an end, still describing the cats and where they are as they go: its old
  prompt asked for every sentence to say which cat, what it looks like, what it does and where, and to keep going, so
  every model wrote a list of near-identical sentences until it hit the length limit.

### Fixed

- The Diffusion page lists only the LoRAs for the image model that is loaded (all of them while none is): with FLUX 3
  Image Klein loaded, MOSS-Image's showed under it, switched off ("Made for MOSS-Image").

## [0.15.0] - 2026-12-17

### Added

- **Mistral 5 Nano**, Mistral's 95B mixture-of-experts model with 7B active (its NemoChonk-Nano-95B-A7B preview
  checkpoint): Q2, Q3 and Q4 packages (40, 49 and 59 GB), converted from Mistral's checkpoint, the Q4's experts
  Mistral's own MXFP4. The experts the GPUs can't hold run on the CPU. It sees images (its Pixtral encoder, in the
  packages), calls tools, and takes reasoning effort low, high (its default) or max. Speculative drafting with its own
  MTP layer is off by default (Drafting, in the model's settings): it speeds up one or two streams and costs VRAM that
  would hold experts. On an RTX 4090 and an RTX 3090, with all of the Q2's experts in VRAM, one stream runs at 135
  tokens a second with it and 92 without; on one RTX 3090, 85 and 80 (Q4: 78 and 68). Refusal override applies
  OpenUncensored's abliteration (its author counts 3 refusals of 100 harmful requests in place of 98). Residual view
  paints it beside FLUX 3 Image Klein (a 162 MB projection, a download from its section of the status panel), more
  loosely than the Qwen models; not yet beside MOSS-Image. Not yet: code completion (its fill-in-the-middle format is
  not known to be trained).

## [0.14.3] - 2026-12-16

### Changed

- **Qwen3.8 Flash Next and Qwen4 35B A3B decode faster where some experts stay in RAM**: on one RTX 3090, one stream
  of the Flash Next Q3 at 44 tokens a second (0.14.2: 38) and of the 35B Q4 at 107 (88), 8 streams 136 (123) and 425
  (426). The CPU's expert kernels for Q5_K, Q6_K, IQ3_S and IQ2_S are faster, a few missed experts are split over more
  of the CPU's threads, and a short step's routing reaches the CPU without a copy of its own.
- **MOSS-Image's turbo LoRA is a 36 MB download** in place of 1.19 GB: akhaliq's MOSS-Image-SFT-4-steps cut to rank 8
  (`tool/lora_cut.py`), its pictures as sharp as the original's and closer to them than the Q8 package's are to the Q4's.
  A 1024 x 1024 picture takes 1.86 s on an RTX 4090 (the original: 2.1 s). Where 0.14.2 downloaded the original it
  stays, and works as before. The Diffusion page calls them MOSS-Image Turbo and MOSS-Image Turbo (the 1.19 GB
  original).
- Residual view with Qwen4 35B A3B no longer needs DFlash2 drafts switched on by hand: on Auto they are on while
  Residual view is (its pictures read the drafter's inputs), and off otherwise.

### Fixed

- Test prefill answered "The front end did not answer" in builds made on Windows, whose copy of RUNTIME.md has CRLF line
  ends.
- Residual view's section of the status panel asked for DFlash2 drafts with Flash Next where they were on, on Auto.

## [0.14.2] - 2026-12-16

### Added

- **MOSS-Image**, a second image model: text to image, Qwen 3.5 9B as its text encoder. Q4 and Q8 packages. Its
  first download brings a turbo LoRA too, akhaliq's MOSS-Image-SFT-4-steps, in force: 4 steps without guidance, about
  2.4 s for 1024 x 1024 on an RTX 4090 (28 guided steps without it, 20 s). It is a LoRA like the others on the
  Diffusion page, to turn off or delete (it does not come back), and it stays on when the app starts again; while it
  is on, pictures from the images API and the Chat page take its 4 steps, and Residual view's Steps is locked at 4.
  The Diffusion page searches Civitai for LoRAs made for it ("MOSS Image") and keeps each model's LoRAs apart.
- Residual view with Qwen 3.5 9B and MOSS-Image, no projection needed: the 9B's last layer is what MOSS-Image's text
  encoder reads. With the 27B, the 35B and Flash Next, maps onto the 9B's rows (`residual-view-<model>-moss.bin`) work
  the same way; with FLUX 3 Image Klein, projections for the 9B, the 27B and Flash Next beside the 35B's
  (`residual-view-<model>-flux3k.bin`). Each is a download from Residual view's section of the status panel, which says
  what the loaded pair still needs. Less lettering works with MOSS-Image too.
- Chat: a message that is plainly an image prompt (a scene, subject or style, no question) is drawn right away.

### Changed

- The image models, their LoRAs and the loaded one's settings moved from the Model page to a page of their own,
  Diffusion, under Model in the navigation; the Model page has the language models alone.

## [0.14.1] - 2026-12-15

### Added

- Dashboard: the cards under the timeline move. Drag one by its header to another column, or to another place in its
  own; the arrangement is kept, as is whether each card is rolled up. There are two columns under the timeline and a
  narrower one beside it, under it too when the timeline is full width; Streams is under them, as wide as the timeline.
- Heatmap: Gain, at its most by default, to turn down when the colors saturate, and Clear.
- Residual view: a button on the picture makes it as wide as its card, with the controls under it in two columns, and
  Clear empties it.

### Changed

- **DeepSeek V4.1 Flash reads prompts faster**: from 64 tokens a step its experts run on the tensor cores. With the Q2
  on four RTX 5090s the first token of a 1000 to 16000 token prompt comes 12 to 17% sooner. The Q4's experts, MXFP4,
  run as before.
- Residual view, Blended: every picture takes new noise, whatever Seed says (the same noise, painted on again and again,
  became part of the picture, and no Change setting took it out), and once a picture's layout has stopped changing for
  8 in a row, the next one starts from noise alone.
- Residual view's section in the status panel shows only when something it needs is missing, and its switch is no longer
  in the Model page's image section (Update on the Dashboard turns it on and off). With no picture it says nothing.

## [0.14.0] - 2026-12-14

### Added

- **Tail skip**, under Hacks in the model settings (`tail_skip`), off by default: while decoding, the lowest weighted of a
  token's experts are left out when they are not in VRAM, instead of waiting for the CPU. It is faster the more the GPUs
  miss, and it changes the answers and may degrade their quality. For Qwen 3.8 Flash Next, the 35B, DeepSeek and GLM.
- Model page: every LoRA has a Delete button, and Civitai's list is there from the start, the most downloaded first.
- Streams: a click on a picture opens it larger.
- Residual view: Update turns the pictures on and off, and "Follow to end" (`dream_follow_end`) keeps them with a stream
  until it ends, whether they follow the newest or the longest.

### Changed

- **DeepSeek V4.1 Flash is the 1214 release**, DeepSeek's new checkpoint of the same model, and its packages no longer
  have a date in their names (`DeepSeek-V4.1-Flash-Q4.flashbang.zip`). Packages of 1017 that are already here load and
  run as before. The Model page shows them in pink, with an Update button beside Load: it downloads 1214, and once that is
  checked it removes the 1017 package.
- The 1214 packages repackage AtomicChat's GGUFs: GSQ-RCO IQ2_XXS (Q2), AD-Q3_K (Q3) and AD-MXFP4 (Q4, the experts in
  the precision DeepSeek released them in). The DSpark drafter is converted from DeepSeek's weights, and the abliteration
  is the one made for 1017, which works on 1214 as it is.
- Residual view's modes are Snapshots and Blended (`dream_mode`; `dream` is now on or off), its steps 1 to 16, 4 by
  default (`dream_steps`), Change goes from 1 to 10, and Strength is called Exaggeration. A picture fades into the next
  faster when they come fast. `dream: continuous`, `dream: snapshots`
  and `dream_follow: stay` in a `flashbang.yaml` of 0.13.0 are ignored with a note.
- Test query asks something else each time: 40 queries, code, JSON, stories, tables and letters, of 500 to 3000 tokens.
- Dashboard: the compute load is twice as high, and the heatmap fills its card.
- Settings: the command line is only the arguments, those changed first, and every setting's name says its key.
- LoRAs with a crude name are listed only with NSFW on, and one without a picture for everyone shows one of its
  versions for another model.
- Model page: the Refusals section is called Hacks. Reload is gone; Restart engine is in the header when it is needed.
- Less text: no count of running streams in the header, and shorter notes on the Chat page.

### Fixed

- Model page: a discarded download no longer offers Resume.

## [0.13.0] - 2026-12-14

### Added

- Residual view's projection for the 35B and FLUX 3 Image Klein is a download of 184 MB in its section of the status
  panel, which also says what else is missing: the image model loaded beside the 35B, and DFlash2 drafts (`dflash`). It
  goes into the models folder, where the engine finds it when it starts with those (`dream_map` names another), and takes
  as much VRAM on the image model's GPU.

### Changed

- **In mind is called Residual view**, and says that it is an experiment. It shows only with the 35B loaded, the one model
  there is a projection for, and is rolled up in the status panel and on the Dashboard until it is opened. Its setting
  (`dream`) is still off by default, and the eyes in Streams show only while it is on.

## [0.12.1] - 2026-12-14

### Added

- **Image generation**: FLUX 3 Image Klein (Q4, Q8) runs in the engine, beside a language model or alone, with
  OpenAI's `/v1/images/generations` (streamed previews, `quality` as 4, 8 or 16 steps, png, jpeg, webp; also `steps`,
  `seed` and progress events). It shares a GPU with the language model in pieces of about a millisecond on the same
  stream, at `image_share` percent of the time while replies run (25 by default), or has a GPU of its own (`image_gpu`).
  On an RTX 4090 a 1024 x 1024 picture takes 5.0 s alone; beside one stream of the 35B Q4 on the 4090 and a 3090 it
  takes 18 s and the stream runs at 164 instead of 172 tok/s. The Q4 takes 4.7 GiB of VRAM and 1.9 GiB of RAM, off what
  the language model gets. Where they share a GPU, a `reserve_mib` below the automatic reserve is raised to it.
- **LoRAs** for FLUX 3 Image Klein: the `.safetensors` files in the models folder and its `loras` folder are on the
  Model page under the image model, each with a switch and a strength, to use one or mix several. A change needs no
  restart (the next picture has it) and normally no more VRAM; one LoRA of rank 32 makes a picture about 20% slower.
  Under them is a search of Civitai that lists only LoRAs for this model, as a list or thumbnails, with their
  descriptions and trigger words, and downloads them; an API key can be saved for those that need an account, and NSFW
  ones are hidden unless switched on. With Load models at start on, the set is kept for the next start. The Chat page
  adds a missing trigger word to the language model's prompts.
- The Chat page gives the language model a tool to draw with while an image model is loaded; an image model alone draws
  each message. Saved chats keep the pictures.
- **Load models at start** (Settings, `auto_load`; off by default): starts with the language model and the image model
  that were loaded when Flashbang last ran.
- The Model page lists the image models in a section of their own, Image generation, under the language models.
- An image model alias (`image_alias`, `local-diffusion` by default, empty for none), which `/v1/models` lists beside
  the loaded image model's name as it does the model alias.
- The Dashboard's Streams show the images being made beside the language model's streams: the steps done and a thumbnail,
  of the previews a client asks for and of the finished picture.
- **Test prefill** and **Test image** in the header, beside Test query: a prompt of up to 32K tokens that no cache has,
  for one token of output, and a 512 x 512 cat, another one each time.
- **Loop story** in the header: stories about cats back to back, each in another of 60 scenes, until it is turned off.
- **In mind** (`dream`; off by default, an experiment): pictures of what the language model has in mind while it replies,
  painted by FLUX 3 Image Klein from the model's internal state rather than its words, one that goes on changing or a
  new one each time, in the status panel and on the Dashboard, with the last 100 to look through. It works with the 35B
  and its DFlash2 drafts (`dflash`), and needs a projection file fitted for the two models (`dream_map`), which neither
  the installer nor the packages contain. With the 35B Q4 on an RTX 4090 and a 3090 a 256 x 256 picture comes every
  0.9 s, and one stream runs at 154 instead of 162 tok/s.
- **Expert cache miss heatmap** on the Dashboard, beside Compute load, for mixture-of-experts models: a row per layer,
  layer 0 on top, and a column per step, black where every expert was in VRAM and from red to white the more of them
  missed. It stands still while nothing runs; point at it for the layer, the step and the count.
- Compute load, the heatmap and KV page table roll up to their header with a click on their name (kept in the
  browser).
- A speed record in the status panel, the highest tokens / s the Dashboard has shown in this browser, with a Reset button.

### Changed

- The model alias (`model_alias`) is `local-model` by default instead of `current`. Requests that still say `current`
  work: a request's model name selects nothing.
- The Model page has what is loaded on top, then the language models, the loaded one's settings, the image models and
  theirs. Each list has its own selected package beside it.
- A long prompt alone on two GPUs runs about 21% faster where every expert fits in VRAM: its next chunk also starts on the
  wave it calls home, which waited for the chunk on the other wave, with the second GPU idle meanwhile. The 35B Q4 on an
  RTX 4090 and a 3090 reads 22,016 tokens in 5.2 s instead of 6.2 (`--mode bench --streams 1 --gen 64`).
- A fresh install of the 35B or GLM starts with the experts that coding uses most in VRAM, as Flash Next and DeepSeek
  already started from statistics of theirs, instead of arbitrary ones until the cache has adapted. Where not every
  expert fits, the first request is faster: the 35B Q4 on an RTX 3090 with a quarter of its experts in VRAM takes 3.1 s
  instead of 4.4 for a coding prompt of 1.3K tokens and 16 tokens of reply, and 2.0 instead of 3.0 with half of them;
  GLM Q2 on the 3090 2.9 s instead of 4.6 for a short one, 25 instead of 27 for one of 1.2K tokens. Later requests run
  as before. Statistics already beside a package are kept. Thanks to u/nasone32 on Reddit, whose post about expert
  cache misses by layer led to this.
- The timeline shows the handoff between GPUs (`residual`) as long as its copy takes, without its wait in the driver.
- The status panel's tokens / s follow a change within half a second, instead of averaging two.
- The header says which port Flashbang serves on.
- The switch for the abliteration is called Refusal override (Abliterated before); its key is still `abliterated`.
- GPU numbers are `nvidia-smi`'s everywhere. With `head_gpu` set, the log, the timeline, the layer split and the
  warning about CUDA graphs without VRAM counted the GPUs in the order the layers run over them, so GPU0 could be
  another card there than in the settings and on the Memory page. The timeline's rows stay in that order, each with its
  card's name; `split` goes by it too.
- On a GPU with a display attached that the language model fills, 1 GiB more VRAM stays free by default
  (`reserve_mib`): other programs had only about 450 MiB, and when one took more, such as a browser, Windows paged VRAM
  and the whole GPU stopped, for 300 ms at a time up to many seconds. A few hundred fewer experts stay in VRAM (the 35B
  Q4 on a 4090 alone: 6,849 instead of 7,365 of 10,240). Where the model fits with room to spare nothing changes.
- The KV disk cache checks its limits at most once a minute, not after every snapshot (60 ms with 27,000 files).

### Fixed

- With only an image model loaded, a setting changed that waits for a restart shows so (the Model page stopped updating).
- The status panel's labels no longer wrap beside a long value, and a click on its Speed test button is not lost when the
  panel is redrawn under it.
- The engine read a stream's memory after freeing it whenever a reply ended by itself, which could have crashed it.
- A setting that rebuilds the memory (slots, context pages, KV format, VRAM budgets), changed just as a stream's
  snapshot was done, could give a slot or a page of the KV cache to two streams.
- The KV disk cache deletes only files of its own: in a folder shared with others it deleted every `.tmp`, `.kv` and
  `.kvp` file it did not know.
- `flashbang.yaml` and `desktop.json` keep their old contents when the new ones cannot be written (a full disk).
- Cancelling a download while it is being checked stops it, rather than installing the package and saying cancelled.
- A chat deleted while it was being saved came back.

## [0.12.0] - 2026-12-11

### Added

- **An abliteration in every package**, for all seven models, off by default: the Refusals switch in the model's
  settings (`abliterated`) takes the refusal directions out of what the layers write, live, without a reload and with
  the running streams going on. The packages carry the directions (0.02 - 1.3 MB) instead of edited tensors (3.5 - 32
  GB), one edit of each layer's output whatever the quant, after the community's abliterations: orcarouter's of Flash
  Next and the 27B, SC117's of the 35B, wangzhang's of the 9B, AtomicChat's of DeepSeek, OpenUncensored's of Inkling,
  huihui-ai's of GLM (RUNTIME.md 2.7; `tool/abliteration.py`). Refusals of 100 harmful requests, thinking off: Flash
  Next Q3 99 -> 0, the 35B Q4 96 -> 2, the 27B Q4 99 -> 1, the 9B Q4 99 -> 0, DeepSeek Q2 97 -> 6, GLM Q2 99 -> 11,
  Inkling Q4 100 -> 23. On harmless prompts the outputs stay near the stock model's (mean KL divergence 0.01 - 0.04, the
  35B's 0.19). GSM8K, 500 problems: the 9B 88.4% against 87.6% stock, the 27B 84.4% against 87.2%, the 35B 92.6% against
  95.8% (0.11.0's patch 93.2%). With it on, decoding on two RTX 5090s (`--mode bench --mtp 0 --dflash 0 --copy-drafts 0
  --promote 0`, 1 and 16 streams) is 3 - 4% slower with the 27B (74.5 -> 71.6 tok/s at one stream), the 9B and Inkling
  (1% at 16 streams), and the same within run-to-run variation with the 35B and Flash Next. With it off the engine
  computes as before, as fast. Packages downloaded before need a new download to have it; the setting says so.

### Removed

- The abliterated variants (Unlock) of Flash Next and the 35B, their patch packages and `patch`: the setting replaces
  them. `*-Abliterated.flashbang.zip` files in the models folder can be deleted.

### Changed

- The Windows engine is built with CUDA 12.9 and Visual Studio 2022 alone, instead of CUDA 11.2 with VS 2019's
  compiler, and needs an NVIDIA driver 575 or newer: with an older one it says which CUDA version the driver supports.
  RTX 50 and RTX PRO Blackwell GPUs run code of their own (sm_120a) instead of RTX 30's compiled at startup, with NVFP4
  experts on their FP4 tensor cores (`fp4_parts`) as in Linux builds; RTX 30 and 40 run sm_86 code as before (sm_89
  code of their own computed the same, no faster). The matrix kernels compute as before; of `ops.cu`'s math, CUDA 12's
  `powf` rounds RoPE frequencies exactly more often (94% of them, 11.2's 53%) and `erff` (GELU) a little less (91%,
  98%), and the RoPE angles come out closer to exact at 262K positions (0.0013 radians off at most, 0.0069 before), about
  as close at 1M (0.018, 0.014). So outputs shift at near-ties: the goldens of the 35B (Q2 to Q6), Flash Next, the 27B,
  Inkling and GLM, in the three modes and long, agree with their references in 6132 tokens instead of 6138, by model
  and mode a few more or a few fewer (the 35B Q4's long ones 178 of 192 instead of 187, its Q2's 190 instead of 186);
  54 cases miss instead of 57, 12 of them with a logit gap of 0.3 or more instead of 14. Speed is the same within
  run-to-run variation (`--mode bench --mtp 0 --promote 0 --prompt-len 2000`, 1 and 8 streams; 4090 + 3090): tokens a
  second a stream while decoding, the 35B Q4 39.3 / 40.5 against 38.6 / 40.3, the 27B 42.6 against 42.6, Inkling 122.8
  against 122.1, GLM's Q2 11.5 against 11.7, and first tokens as soon. The engine is 81 MB instead of 52.
- `tool/check_context.cu`'s RoPE check compares with the exact angle, less what a float angle may be off by however
  its compiler rounds it (up to 0.06 radians at a million positions), instead of with the host's float formula, which
  only an 11.2 build matched within its tolerance there.
- `mtp_chain_streams` 0 (auto) is 2 with DFlash2 (Flash Next's default) instead of 4: the third and fourth chain slots
  paid only at 3 or 4 streams, within noise, and took about 370 resident experts (760 MiB) at every load (TUNING.md
  2.1).

### Fixed

- With some experts on the CPU, automatic `kv_pages` counted the automatic slots (about 29 on a 24 GB GPU) even where
  `slots` was set, so one slot with a 32K context took 910 pages instead of 256: 1.6 GiB of VRAM the experts now get.

## [0.11.0] - 2026-12-11

### Added

- **Abliterated variants** of Flash Next (Q2, Q3, Q4) and the 35B (Q2, Q3, Q4, Q6): community abliterations, which take
  the refusal direction out of the matrices that write to the residual stream (the 35B's per layer over layers 8 to 33,
  Flash Next's one direction for all of them), as patch packages (`<model>-<quant>-abliterated`). A patch holds the
  tensors that differ from its package and replaces them as the model loads (`patch`, `--patch`); each is checked against
  the SHA-256 of the very tensor it was made for, so a patch over another package or build is refused.
  `tool/patch_zip.py` takes them by byte ranges from the abliterations' GGUFs, quantized by llama.cpp as
  deterministically as the packages' own: SC117's of the 35B and of Flash Next's Q2 and Q3, NeosQ's quant of
  orcarouter's for Flash Next's Q4. They are 3.5 / 4.2 / 5.7 / 6.0 GB for the 35B, 12.2 / 21.4 / 32.4 GB for Flash
  Next, published beside their packages. The 35B's patched Q4 agrees with SC117's GGUF on llama.cpp in 195 / 196 / 199
  of the goldens' 200 tokens (`--mode test`, `--incr 1`, `--batch 5`), the stock package in 188 / 192 / 191; against
  the stock goldens every patch comes within 5 tokens of its package's own count. In 12 chat prompts each, the 35B's Q4
  and Flash Next's Q3 reasoned through the technical ones as their packages did and answered the ones those refused.
- **GLM 5.3 Flash Q4** (`glm-q4`): ggml-org's Q4_K GGUF, 188 GB.
- **GLM on GPUs that hold all of it**: prompt steps of up to 1024 tokens and 128 logit rows (`step_tokens`; else 256
  and 64), so an expert's weights are read once for four times the rows; attention and the float matrices on the tensor
  cores; the DFlash2 pass before later steps' layers on the last GPU (`drafts_first`, auto for GLM), so a wave's next
  step never waits for its drafts; NVFP4 experts on the FP4 tensor cores of RTX 50 and RTX PRO Blackwell GPUs
  (`fp4_parts`), in engines built with CUDA 12.9 or newer (`rt/build.sh` on such a GPU; the Windows build's CUDA 11.2
  cannot). Against vLLM, SGLang and llama.cpp on four RTX PRO 6000s with an NVFP4 build of the 4-bit model, 1 to 64
  coding streams (`misc/glm-5.3-flash-q4-rtx-pro-6000.md`): faster than llama.cpp by 9-11% at one stream, 2.1 to 2.5
  times at 8 and 3.0 to 3.4 times at 64, where it reaches 71-80% of vLLM's speed (which runs tensor parallel); on two of
  the cards it holds 128 streams (919 tok/s without drafts), vLLM about 23.

### Changed

- Model page: a package's variants under it in violet, as Unlock, their size as + the patch's; downloading one
  downloads its package first, and its cell shows that progress. A loaded package's cell is lit, a loaded variant's
  package with it; the actions are larger, and the one a click on a cell asks for next glows for a moment.
- The packages on the Hub no longer come with .torrent files.
- The default layer split counts GLM's three layers without experts as 0.6 of a layer each; GLM's snapshots from
  before are not reused.
- `tool/bench_api.py`: the rate while every stream decodes, prompt speed, and more than 100 streams.

### Fixed

- With DFlash2 drafting for more than 8 streams, a 256-token step read past its 64 logit rows and crashed; a step now
  drafts for at most as many streams as its logit rows hold.

## [0.10.1] - 2026-12-10

### Changed

- A layer's CPU experts no longer wait for all of its DRAM cache misses to be read: each domain's cached experts start
  as soon as the routing lands, each missed one when its read is done (Flash Next, the 35B, GLM and DeepSeek). On a
  4090 + 3090 with a 2300-token prompt (`--mode bench --streams 1 --mtp 0 --promote 0 --context 32768 --slots 4`), GLM's
  Q2 reads it from a cold cache in 40.7 s instead of 46.3 (bench's warm-up pass, `--preload off`), and with a 32 GiB
  cache its first token comes at 50.2 s instead of 59.3; Flash Next's Q4 with a 20 GiB cache at 12.6 s instead of 13.3.
  The output is bit-identical.
- A promotion's expert taken from a DRAM cache shows in the timeline as a copy, and as a load only when it is read from
  the files; bench prints how many were (3 of 3049 in a GLM run with a full cache).
- The background preload's reads wait while a step's are in flight, so a prompt that comes before the DRAM cache is
  full has the drive to itself. GLM's Q2 read a 284-token prompt right after a start in 11.3 s instead of 11.6 (two
  runs each; 4090 + 3090, a 64 GiB cache, `--mode bench --prompt-len 284 --streams 1 --mtp 0 --promote 0 --preload
  background`): the prompt needs about 54 GB of experts either way, so the drive's speed sets most of it. The output is
  bit-identical.
- An auto `kv_dram_mib` makes way for an auto `expert_dram_mib`, down to 1 GiB, so a model whose CPU experts nearly fit
  gets all of them (a snapshot the smaller cache drops is still on disk): GLM's Q2 on 128 GB of RAM caches its 72.6 GiB
  of CPU experts instead of about 71.8 and keeps 6.7 GiB of snapshots instead of 8. A 284-token prompt the cache had
  not seen came with 16 tokens in 7.1 s instead of 7.4, and in 8.3 with a 64 GiB cache (two runs each; 4090 + 3090,
  `--mode bench --prompt-len 284 --streams 1 --gen 128 --mtp 0 --promote 0 --preload wait`); the preload takes 16 s
  instead of 13 at 64 GiB.

### Fixed

- GLM and DeepSeek rounded their resident experts differently from run to run, so a prompt could continue differently:
  the GPU plan listed each expert's tokens in whatever order its threads arrived, and the grouped GEMV's passes of 8
  rows give a row's bits by its place. The plan now lists them in token order, in every model's engine. GLM's golden
  gaps, which varied by up to 0.1 between runs, now repeat exactly in all three modes. Flash Next, the 35B and Inkling,
  whose GPU experts take that path only in steps under 32 tokens, give the same results as before.

## [0.10.0] - 2026-12-09

### Added

- **GLM 5.3 Flash** (`glm`, llama.cpp's `glm5-next`): a 320B MoE with 18B active, of 45 layers: KDA linear attention in
  three of four, sparse latent attention (MLA with an indexer choosing the blocks) in every fourth, 4-stream
  hyper-connections, 288 routed experts (8 a token) beside a shared one, the first 3 layers dense. Packages from
  ggml-org's GGUFs: Q2 (`glm-q2`, their Q2_K_S, 117 GB) and Q3 (`glm-q3`, their Q2_K mix with Q4_K down experts, 141 GB).
  The experts the GPUs cannot hold run on the CPU from a DRAM cache. Its vision encoder (llama.cpp's glm5v) and incoai's
  DFlash2 drafter (1.25 GiB), on by default and drafting for one stream: `mtp_streams` auto is 1 for GLM, since more
  drafting slots' KDA states would take the VRAM of its experts. The packages carry its MTP layer, which the engine does
  not run yet. On a 4090 + 3090 (the 3090's SM clock locked) the Q2 writes code at 14.6 / 9.4 / 5.4 / 3.1 tok/s a stream
  at 1 / 2 / 4 / 8 streams, llama.cpp b13104 on the same GGUF at 12.7 / 7.8 / 4.5 up to 4, and one stream's first token
  after about 1.2K tokens comes at 16.8 s, llama.cpp's at 17.2 (`misc/timing-charts.md`).
- GLM in the API: its tool calls (`<tool_call>NAME<arg_key>..</arg_key><arg_value>..</arg_value></tool_call>`) streamed
  with their values typed by the tool's schema; `reasoning_effort` low, high or max (none and minimal mean low, medium
  high, xhigh max); `clear_thinking` on unless the client sets it; temperature 1 and top_p 0.95 by default; images as
  llama.cpp plans them (16 to 8000 tokens).

### Changed

- The CPU experts in Q2_K and Q4_K run AVX2 kernels of their own: integer sub-block scales through vpmaddwd, the mins
  once per 256 block from Q8_K's group sums, in 4-row tiles at any row count (twice the packed path's speed from 16
  rows). Before them GLM's Q2 wrote code at 7.7 tok/s with one stream (DFlash2, through the front end), now at 12.0 with
  the 3090's clocks unlocked; a 1185-token prompt's first token comes at 12.3 s instead of 17.1 (`--mode bench --streams
  1 --mtp 0 --promote 0`). Flash Next's Q4, whose gate and up experts are Q4_K, decodes one stream at 24.3 tok/s instead
  of 21.6 and reads a 2300-token prompt in 10.5 s instead of 11.2 (`--mode bench --mtp 0 --promote 0 --context 32768`,
  with the same split); the 35B's Q3 and Q4 use them where their experts miss VRAM.

## [0.9.0] - 2026-12-08

### Added

- `tool/dspark_pack.py` converts a DSpark checkpoint of Inkling 2 Mini into a GGUF laid out as llama.cpp's, to compare retrained
  drafters with the packages'. intuit's and algr-net's ran stories faster but code and thinking slower (TUNING.md), so the
  packages keep theirs.

### Fixed

- Inkling 2 Mini answered some Test queries with babble (9 of 48 with the Q4): from the second click on, the story's opening came
  after the prompt outside any message, since Inkling's template ends before the model's turn. It now opens the model's message (0
  of 48). The Test query and the speed test also ask Inkling for its least thinking (`reasoning_effort` none; its template has no
  `enable_thinking`). The sampling settings were not the cause: Inkling's defaults are temperature 1 (its model card's), top_p
  0.95, top_k 20 and no penalties.
- `fe\build.bat` stops when it cannot copy the new front end (while it runs) instead of reporting it built.

## [0.8.9] - 2026-12-08

### Added

- Flash Next drafts with DFlash2 by default: incoai's 5-layer block drafter (Apache-2.0) over the model's hidden states, in the
  new packages (725 MiB). It drafts 7 tokens a step in place of the MTP layer, and a step verifies as many as pay for their rows. The
  Q3 on a 4090 + 3090 writes code at 132 / 107 / 67 / 38 tok/s a stream at 1 / 2 / 4 / 8 streams instead of 112 / 90 / 60 / 39 with
  3 MTP drafts, stories at 113 instead of 104 and, with thinking on, code at 84 instead of 79 (one stream; `misc/timing-charts.md`,
  TUNING.md). On one 3090 code runs at 55 tok/s instead of 45 with one MTP draft, the default until now, and with its VRAM limited
  to 15300 / 11300 MiB at 35 / 24 instead of 31 / 19. Long prompts read about 5% slower there (20K tokens in 76 s instead of 72).
  As with several MTP drafts a step, greedy text can differ from run to run where two tokens are nearly tied. A package from before
  0.8.9 has no drafter and keeps drafting with its MTP layer.

### Changed

- `dflash` is `auto`, `0` or `1`. Auto, the new default: on for Flash Next, off for the 35B and the 27B, as before.

### Fixed

- Flash Next's Q4 computed the last row of some steps from partly stale inputs, those whose rows are 2 more than a multiple of 4:
  one stream verifying one MTP draft, two streams in one step, a prompt's chunk of such a length (since 0.8.4 at least). With 2 rows a
  step it agreed with 160 of the goldens' 200 tokens (`--mode test --batch 2 --waves 1`), now with 196. The other quants and models
  were not affected.

## [0.8.8] - 2026-12-08

### Changed

- The 35B reads prompts two to three times as fast on a 24 GB card. On a 3090 at 300 W through the front end with the default
  drafts (about 20K tokens of source code, 160K context, `--vision 0 --kv-format e4m3`, the mean of 6) the first token comes after
  7.7 s instead of 24.6 with the Q3 and 10.8 s instead of 25.5 with the Q4. Without drafts, which leaves more VRAM for experts
  (`--mode bench --streams 1 --mtp 0 --copy-drafts 0`), 22,016 tokens take 7.4 s instead of 25.9 and 8.4 instead of 27.0. Attention,
  the choice of the blocks it reads and the experts of a prompt's chunks have new kernels, most of them on the tensor cores. Flash
  Next's prompts take as long as before, since the CPU's experts set their pace, and 4 short streams of it decode 2% slower (21.0
  tok/s each instead of 21.4).
- The 35B also writes faster after a long prompt: in the same runs the Q3 at 161 tok/s instead of 142 and the Q4 at 118 instead of
  110, without drafts 121 instead of 90 and 88 instead of 70.
- The 27B's prompts: 8,192 tokens of the Q4 in 7.5 s instead of 10.5 on the 3090. Several streams of it with contexts of a few
  hundred tokens decode up to 1.4% slower.
- Greedy output can differ from 0.8.7's where two tokens are nearly tied: attention rounds its queries and weights to 16 bits. The
  goldens agree as often as before.

## [0.8.7] - 2026-12-07

### Changed

- Flash Next and the 35B: several streams at once run faster where the GPU computes nearly all of their experts. With `waves` 0
  (auto) the decoding streams then share one step per GPU instead of spreading over two, which read every weight twice; where the
  CPU computes more of the experts they spread as before. Prompts still use every wave.
- The 35B's decode steps are shorter: its hyper-connections' reads run in 3 kernels instead of 8, with the same output, and
  independent kernels of both models run side by side in the CUDA graphs. With every expert on the GPU and no drafts a 3090 runs one
  stream of the Q3 at 125 tok/s instead of 102 (`--mode bench`).
- Together, the 35B Q4 on a 3090 at 300 W with its default drafts, tok/s per stream at 1 / 2 / 4 / 8 streams: prose 122 / 109 / 80 /
  48 instead of 103 / 67 / 54 / 38, code 144 / 90 / 66 / 42 instead of 133 / 66 / 52 / 38 (`misc/qwen-4-35b-a3b-q4-3090.md`,
  `misc/qwen-4-35b-a3b-q3-3090.md`).

### Fixed

- The CUDA graphs of the 35B's longer MTP drafts could need more VRAM than was set aside for them (since 0.8.6); larger steps then
  ran without graphs, more slowly. The default `reserve_mib` counts them.
- The dense models' greedy output could change from run to run (since 0.8.5): `k_few` added its partial sums in the order its blocks
  finished. They are added in a fixed order.

## [0.8.6] - 2026-12-07

### Changed

- Qwen4 35B A3B: the packages have Qwen's new MTP layer ("Update MTP weights (1207)"), whose second and third drafts stand
  more often. With it one stream gets up to 3 drafts a step by default (`mtp_depth`; it was 1) on GPUs with at least 14 GB of
  VRAM in all: the Q4 on a 3090 at 300 W writes code at 133 tok/s instead of 109, and prose as fast as before. With
  `mtp_depth 3` set, 2 streams of code run at 83 tok/s each instead of 67 and 4 at 60 instead of 54, prose slower
  (`misc/qwen-4-35b-a3b-q4-3090.md`). A package downloaded before works as it did; to get the new layer, delete it on the
  Model page and download it again.
- `mtp_chain_streams` 0 (auto) is 4 for Flash Next and the 35B only with `mtp_depth` set above 1 or `dflash`, else 1.

## [0.8.5] - 2026-12-07

### Changed

- The dense models' matrix products of up to 64 rows run in a new tensor-core kernel (`k_few`), where up to 8 rows cost
  little more than one, so drafts and more streams cost little. A step of the 27B Q4 on a 3090 at 300 W takes 25.7 ms
  instead of 40.7 at 4 rows and 28.0 instead of 47.8 at 8, its Q3 27.3 instead of 35.1 and 29.4 instead of 43.5, its Q2
  27.2 instead of 33.4 and 29.5 instead of 42.4; one row takes what it did.
- Qwen3.8 27B: up to 3 MTP drafts a step by default (`mtp_depth`; it was 1) while at most 8 streams run
  (`mtp_chain_streams`, 16 before for the dense models, still so with DFlash2). They take 1 GiB of RAM. With both changes
  its Q4 on a 3090 at 300 W writes prose with MTP at 72 tok/s instead of 55 for one stream and 49 instead of 30 for each of
  8, and code with DFlash2 at 104 instead of 76 and 53 instead of 38 (`misc/qwen-3.8-27b-q4-3090.md`).

## [0.8.4] - 2026-12-06

### Added

- The loaded model's settings on the Model page, above the models: a switch and a VRAM budget for each GPU, the layer
  split, context, KV cache, streams, formats, MTP, DFlash2 and DSpark drafts, images and the RAM caches, with scheduling
  and drafting folded below. They are saved for that model only (`gpus`, `context`, the formats, the draft and vision
  settings and the expert and n-gram caches used to be shared by every model). Each shows what Auto came to, and the KV
  cache how many full contexts it holds, with a warning when it is smaller than one.
- Restart engine in the header, on every page, while changed settings wait for it or the engine has stopped. A setting
  changed back no longer waits.
- The Settings page ends with the command line that starts the app with the current settings, to copy.
- While a model loads, the dashboard and the tray say what the engine is doing, and a queued stream that it waits for that.
- A dense model that does not fit says how much VRAM is missing.
- Qwen3.8 27B: DFlash2 drafts (`dflash`), z-lab's 5-layer block drafter (Apache-2.0) over the model's hidden states, in the
  Q2, Q3 and Q4 packages (1.25 GiB of VRAM while it is on). Up to 7 drafts a step; faster than MTP, which stays the
  default, on code.
- `tool/bench_api.py`: `--prose` asks for stories instead of code, `--rounds` repeats a run with the next prompts.

### Changed

- A dense model's slots keep one recurrent state whatever they draft, and a log of each step's drafts that undoes the
  rejected ones: 3.8 MiB a draft and slot for the 27B, where a second state took 77.6 MiB. More slots fit, and every
  drafting slot may verify more than one draft. The embeddings chained MTP drafts need (`mtp_depth` above 1; 1 GiB for the
  27B) are in RAM instead of VRAM.
- With DFlash2 a dense model's drafts are chosen by the measured time of each row count instead of a straight line, and its
  sampling candidates are picked on the GPU (`sample_candidates`), as Qwen Flash Next's.
- The Settings page has only what does not depend on the model, the server first; the folders moved there from the Model
  page, and the Memory page shows only what takes the memory.
- `gpus` lists the GPUs to use by their number in nvidia-smi (`0,1`), by default every one from the RTX 30 series on with
  at least a third of the largest one's memory (it was a count, 2 by default; `gpus: 2` in a file still means the first
  two). Per-GPU settings follow that order too, where CUDA used to put the fastest GPU first.
- Automatic sizes follow the machine. `context` is 0, auto: 32K to 256K tokens by the free VRAM (it was 32768). Where
  the whole model fits on the GPUs, the KV cache takes what VRAM is left (it was 1536 tokens a stream), and an automatic
  split moves layers if a GPU would fall short. Where some experts run on the CPU the longer context costs a few
  resident ones (Flash Next with short prompts 6 to 13% slower on two 24 GB GPUs; `context: 32768` gets it back).
  `reserve_mib` is by default what the CUDA graphs need, and 1 GiB where a display is attached (it was 2048,512, too
  little for Flash Next's graphs on the second GPU). The expert DRAM cache holds every CPU expert the RAM allows (it was
  16 GiB), and `kv_dram_mib` and `ngram_dram_mib` follow the RAM.
- `mtp_min_p` is 0, auto: 0.2 with DFlash2, where 0.5 was slower (6% at one stream and 17% at four for the 27B on code), else
  as it was.
- Restart engine, and a setting's change, wait until the engine has taken the changes before them.
- KV snapshot files have new names; those of older versions are deleted at the first start.

### Fixed

- A model took a minute or more to start after the KV disk cache had grown: the engine opened every file in it first
  (10,000 files, at 6 ms for the first open of each). It now reads only their names.

### Removed

- From the UI: the Snapshot button (`POST /snapshot` stays), and settings that are rarely worth changing: the expert miss
  policy (uploading misses to the GPU was slower in all four cases measured: TUNING.md), promotions, the prompt chunk limits and
  other internals. They remain in the file and on the command line.

## [0.8.3] - 2026-12-06

### Fixed

- Copied drafts with more than `mtp_chain_streams` streams running: the first slot weighed its copies as if a step
  would verify all of them, where it verifies one, and could pick a copy over a likelier MTP draft.

### Changed

- Copied drafts' calibration learns from every step: the chance that MTP's first draft stands, and each copied draft's
  (verified or not), from the samples the step kept, so a bin whose copies looked poor is still measured. It also
  fades: each decode step every count gives up 1% to the prior (counts used to halve past 1000 verifications, and
  never changed where no copy was verified), so the last hundred or so steps decide, and a wrong calibration, too
  hopeful or too doubtful, fades over a few hundred. The copied-drafts benchmarks ran within noise of 0.8.2
  (TUNING.md).
- The planner's step cost fit (a + b rows) counts a step as three times its prediction at most: a step held up by
  other work on the machine no longer skews which drafts it verifies.

## [0.8.2] - 2026-12-05

### Added

- Qwen4 35B A3B Q6 (53.7 GB): Unsloth's UD-Q6_K_XL GGUF repackaged (Q6_K experts, its own Q8_0 n-gram table), with
  the vision encoder, MTP layer and DFlash2 drafter like the other quants.
- Copied drafts (`copy_drafts`, default 7) for Qwen3.8 Flash Next and Qwen4 35B A3B: a stream also drafts from its own
  context, up to 7 tokens a step that followed the longest earlier match of its last tokens. They take the place of
  MTP's or DFlash2's drafts where they are expected to bring more tokens a second, and every draft is verified, so the
  output is the model's. One stream editing code (a reply that repeats much of its prompt) ran 1.5 - 1.9 times as
  fast; writing new code, from 4% slower (Flash Next) to 6% faster (TUNING.md).
- `tool/coding_prompts.py`: edit tasks (`coding_prompt(i, tag, edit=True)`), whose answers repeat the excerpt.

### Changed

- `mtp_chain_streams` 0 (auto) is 1 with MTP depth 1, the default, instead of 4: the chain slots keep a recurrent-state
  buffer per copied draft (the 35B 32 MiB each, Flash Next 57), VRAM the expert cache would use, and copies pay only at
  light load. With `mtp_depth` above 1 or `dflash` it stays 4.

## [0.8.1] - 2026-12-05

### Changed

- The Qwen3.8 Flash Next packages are republished with their n-gram table in parts, as the 35B's were in 0.8.0, so the
  Hugging Face Hub no longer flags them as unsafe. Packages downloaded before keep working.

### Fixed

- `tool/model_publish.py`: a model's Hub card names only its own MTP drafter (every card had listed DeepSeek's and
  Inkling's).

## [0.8.0] - 2026-12-05

### Added

- Qwen4 35B A3B: DFlash2 drafts (`dflash`), RadixArk's 5-layer block drafter over the model's hidden states, bundled
  in the 35B packages as Q8_0 (514 MiB more VRAM on the last GPU). It drafts a block of 7 tokens a step, and a step
  verifies as many as their calibrated chances to stand pay for (up to `mtp_depth`, now 0 for auto: MTP 1, DFlash2 7).
  Writing code greedily (with `mtp_min_p 0.2`), one stream runs 13 - 47% faster than with MTP drafts; with thinking on
  and the model card's sampling, as an agent's requests run, and on prose, MTP is faster, so it stays the default
  (TUNING.md).
- `tool/dflash_ref.py`: a numpy reference of the DFlash2 drafter over the engine's dumps (`FB_DFLASH_DUMP`): how
  often the engine's drafts are its own, and how many of each block the sequence keeps.

### Changed

- `tool/model_zip.py` stores a tensor over 4 GiB in parts of whole rows, each its own ZIP entry (the n-gram tables
  of the 35B, Flash Next and DSF), since the Hugging Face Hub's scanner flags a member over 10 GB as unsafe;
  `--split-parts` rewrites a built package so. The 35B packages are republished in parts, which needs this engine;
  packages with the table in one entry still load.

### Fixed

- The Memory page could lose every GPU allocation, the whole bar shown as other usage, until the engine restarted:
  the front end samples the machine metrics only while a browser watches, and a tab coming back after an engine
  restart it missed was sent the stale "backend not ready" after the engine's memory report, which it then dropped.
  The metrics now come first. The page also redraws as soon as a memory report arrives (it had waited up to a second,
  so the bars showed empty for a moment whenever the tab came back).

## [0.7.0] - 2026-12-03

### Added

- Qwen4 35B A3B: a 35B mixture-of-experts model with 3B active, in Q2, Q3 and Q4 packages with its vision encoder
  and MTP drafts (its own nextn layer). It runs on the Qwen3.8 Flash Next code: experts that miss VRAM run on the CPU.
  Its chat template's reasoning efforts are low, high and xhigh: a request's none and minimal turn thinking off, and
  medium is high.

### Changed

- A chat request's sampling values that it leaves out are now its model card's recommendation, for thinking or not as
  the prompt opens its reasoning: the Qwen models' temperature 1.0, top-p 0.95, top-k 20 when thinking, and 0.7, 0.8,
  20 when not; DeepSeek's temperature 1.0, top-p 1.0. Inkling's card names none, so it keeps the server's defaults.
  Completions and infill keep them too. The Qwen cards' presence penalty of 1.5 is left out: a presence penalty turns
  off the GPU's sampling candidates (and chained MTP drafts, `mtp_depth` above 1) for that stream, so a request asks
  for one itself.

## [0.6.0] - 2026-12-03

### Added

- A Chat page in the dashboard, for quick questions and to see that a model works: streamed replies with their
  reasoning, images and text files as attachments, a per-chat system prompt, reasoning effort and temperature, a
  meter of how full the context is, and messages that can be deleted or regenerated. With **Chat history** on
  (Settings, Server; off by default) each chat is saved as a JSON file with its attachments inside, in the `chats`
  folder of the data folder or one of your choosing, and the page lists them to resume or delete.

### Changed

- The tray's menu and the status window's Model button no longer list every installed package: they offer the
  packages that have loaded on this PC before, and **Load model...** opens the dashboard's Model page for the others
  (with nothing loaded before, the Model button opens the page). The status window no longer downloads; the Model
  page does.
- Inkling drafts at every load by default (`mtp_streams` 0 means 64 for it, as for the dense models; its drafts still
  run only while they pay): 16 concurrent streams decode 7-13% faster.

### Fixed

- While streams ran the timeline flickered (since 0.4.1): its clock carried on between telemetry batches past the
  newest data, so the right of the window stayed blank until the next batch filled it, and the busy shares beside
  the rows rose and fell with it. The view trails the telemetry by 100 ms instead of 30, longer than the gaps between
  batches.
- The dashboard warned "no VRAM left for CUDA graphs" for any kernel launch without a graph, with gigabytes free: a
  shape the sealed graph cache was not given at startup launches directly too (Inkling's chained prompt chunks of up
  to 16 tokens, one launch per layer visit). It warns only when a GPU's graph cache has run out of VRAM.

## [0.5.0] - 2026-12-02

### Added

- Chained MTP drafts for the dense models (Qwen3.8 27B, Qwen3.5 9B): with `mtp_depth` 2-4 the MTP layer drafts up to
  that many tokens a step, as Qwen Flash Next's chain does. One stream of the 27B decodes about a fifth faster at
  depth 3.
- `mtp_chain_streams` (0: auto, Qwen Flash Next 4, a dense model 16): chained drafts are verified only while at most
  this many streams run, and only the first this many slots keep a state buffer per draft. Past it a step verifies
  each stream's first draft alone and skips the chain's further passes, so a deep chain no longer costs slots or
  throughput under load.

### Changed

- The dense models draft at every load by default (`mtp_streams` 0 means 64 for them). The cutoff was 6 or 64 by a
  startup benchmark, which on some GPUs gave a different answer from one start to the next; the benchmark now runs
  only for the automatic layer split.
- The dense models' projections of 5 - 32 rows run on the tensor cores in 32-row tiles (`CU_MMA32`) instead of GEMV
  passes or 128-row tiles, so verifying drafts under load costs much less. With both changes the 27B decodes 16 and
  32 concurrent streams about 1.6 and 2 times as fast, and the 9B 8 to 32 streams a quarter to a third faster.

## [0.4.1] - 2026-12-01

### Changed

- KV snapshot files are named by 128-bit keys (two independent hashes of their tokens) instead of 64-bit ones, and
  each file's header holds the whole key. Snapshots saved by earlier versions are ignored and age out.
- The timeline names the attention jobs for the loaded model: QSA mixers for Qwen Flash Next, attention for DeepSeek
  and the dense models, and layers for Inkling, whose stage runs as one job: its bar shows the stage's layers
  ("layers 0-17").

### Fixed

- DeepSeek and Inkling with `kv_format: e4m3` wrote their KV cache four times past it: their kernels have no FP8 KV
  and stored f32 elements into pages sized for one byte each. Conversations could read each other's KV, and a
  snapshot restored after a restart (or whenever its pages had to be copied back) gave the model the wrong context.
  e4m3 is f16 for those two models now (the Qwen models keep it); a model that only fit with e4m3 needs a smaller
  context or another GPU.
- Once a stream ended the timeline scrolled in 250 ms jumps (its clock moved only with the stats frames), and at the
  longer zooms it dropped to two frames a second while spans were still on screen. It now scrolls smoothly until the
  last span leaves the window.
- A Flashbang ended from outside (Task Manager, `taskkill /F`) left its tray icon behind until the mouse passed over
  it: the next start removes it. A logoff or shutdown removes it too.

## [0.4.0] - 2026-12-01

### Added

- `/v1/responses`, OpenAI's Responses API, for clients that speak it (the OpenAI SDKs' `responses.create`, agents
  set to an `openai-responses` provider): the same chat as `/v1/chat/completions` with every model, as output items
  and their stream events, reasoning included. Nothing is stored, so each request sends the whole conversation
  (`previous_response_id` is refused).

### Changed

- An engine that stops (refuses to start with the settings, or crashes) no longer leaves the app stuck: its model
  stays selected with the engine's reason shown on the dashboard, the Settings page and the tray's status window;
  the Settings page still reads and saves the settings with no engine running; Restart engine and Load start it
  again; and the Settings page lists the settings changed since the model last ran, with Undo and restart.
- Inkling's refusal to start when its experts do not fit says by how much, and what would free the VRAM (its KV
  cache's size for the context, the vision encoder's).
- A request to a path the API does not have gets a JSON 404 naming it, instead of an empty one.

### Removed

- `residual_format: f16`, the residual between GPUs in half precision. DeepSeek's residual goes past f16's range at
  the first token, which crashed the engine on two GPUs; bf16 moves the same bytes with f32's range. A settings file
  that still asks for f16 gets the f32 default and a warning.

### Fixed

- Inkling 2 Mini needed about 0.9 GiB more VRAM than it uses: the expert cache kept room for promotions' spare slots,
  which it never has (every expert is resident). Q4 runs on one 24 GB GPU with a 32K context.
- Saving the settings while Inkling or DeepSeek ran wrote the shared defaults of the settings those models have their
  own defaults for (Inkling's `mtp_min_p`, DeepSeek's DRAM caches and `reserve_mib`) into the file, where they then
  replaced the models' own defaults.
- A NaN reaching a model's expert routing or its pick of a token (after an overflow upstream, as f16's at DeepSeek's
  stage boundary) crashed the engine with an illegal memory access: with every score NaN, the pick kept its
  placeholder id, and the GPU wrote and read far past its arrays. Such a row now picks real experts and tokens; its
  output is garbage, but the engine keeps running.
- DeepSeek's tool calls failed about one time in three with "Model emitted an invalid tool call": the Q2 quant often
  writes a call's inner tags without `｜DSML｜`, or a parameter without `string="..."`. Those calls are read now (the
  parameter's schema gives its type).

## [0.3.1] - 2026-11-30

### Changed

- Inkling 2 Mini is faster throughout: a third more tokens a second for one stream, a fifth more for eight, two to
  three times as many after long prompts (8K - 16K tokens), prompts processed 1.4x as fast, and its DSpark drafts
  gain more, most after long prompts.
  - Decode attention splits each row's keys over blocks (a key a lane) instead of a block per KV head walking every
    key in turn (at 8K tokens it took half of each step).
  - The depth mix, the K / V convolutions, routing and the FFN's gather run in fewer, wider kernels; decode rows' loop
    gates in six kernels a visit (were sixteen), their weights in bf16 (the packages' f32 gates hold bf16 values);
    SiTU and decode attention quantize the next GEMM's activations themselves.
  - Independent kernels run side by side in the CUDA graphs (`cu_mark` branches): a visit's six attention
    projections, its message mix beside its attention mix, the routing beside the experts' input quantization, and
    the drafter's projections.
  - Dense projections of 9 - 32 rows run on the tensor cores in 32-row tiles (`CU_MMA32`) instead of GEMV passes of 8
    rows, and prompt chunks' experts in 32-row tiles (`cu_mma_grouped`'s `bm`).
  - The drafter's Markov head scores each draft position's candidates (at least the 256 best of its logits and bias)
    instead of the whole vocabulary at each of its 7 steps, its attention splits the context over blocks, and its lm
    head skips the row it does not read.

## [0.3.0] - 2026-11-24

### Added

- **Inkling 2 Mini** (`ink`, llama.cpp's `inkling2_loop`): a 26B MoE (3B active) whose layers 6-17 run three times a
  token, each visit with its own KV and convolution state; window and global attention with relative-position bias
  and sinks, depth mixes over block inputs, gated loop messages, NVFP4 experts with per-expert scales. Packages from
  Unsloth's UD-Q2_K_XL, UD-Q3_K_XL, UD-Q4_K_XL and UD-Q8_K_XL (`ink-q2` .. `ink-q8`), every expert resident on the
  GPUs. Its vision encoder (`rt/ink_vision.h`, llama.cpp's inkling2v), and its DSpark drafter: blocks of 8 drafts
  from three dense layers over context K and V mixed from the target's features, with a recurrent Markov head; the
  drafts' chances are learned from how often drafts of their probability stood.
- Inkling's replies in the API: thinking blocks as `reasoning_content`, text blocks as content, JSON tool calls with
  their arguments streamed; `reasoning_effort` as its template takes it (none is effort 0, up to max, or 0 - 0.99).
- `tool/model_zip.py` builds Q8 packages; the app lists them beside Q2 - Q4.
- A `port` setting (Settings, Server card; 11434 by default, `--port` overrides it for a run): a new port is served at
  once, requests in flight finish on the old one, and the dashboard follows.
- A model alias (`model_alias`, `current` by default, empty for none) that `/v1/models` lists beside the loaded
  package's name and that always names the loaded model, so a client's configuration survives a model switch.

### Changed

- DeepSeek V4.1 Flash spreads over its GPUs more evenly: a stage may also start at layers 24, 28, 32 or 36, each
  later GPU keeping a copy of layer 20's latents (before, layers 20-39 all sat on the last GPU), so it may split over
  up to 8 GPUs (tested on 2 and 4).
- Slots grown beside a resident model stop where they fit: past the context's minimum the KV pages grow with them.
- The Model page is a row per model with a cell per quant (size colored by fit, installed, loaded or a download's
  progress) and the selected package's details and actions beside them.
- DeepSeek V4.1 Flash packages fit a PC as QFN's do (their weights in RAM plus VRAM), no longer as a dense model's
  (in VRAM alone).

### Removed

- The Memory page's Optimize button: fixed rules for QFN on one or two GPUs that tested nothing and overrode what the
  engine sizes or measures itself (slots, waves, the layer split).

## [0.2.0] - 2026-11-24

### Added

- **DSpark** speculative decoding for DeepSeek V4.1 Flash (the drafter in its packages): blocks of up to 5 drafts,
  each step verifying the drafts whose chance to stand (the drafter's confidence head) pays for the measured cost of
  a row, and the draft pass only while it pays; the drafter's experts in a cache of their own (`mtp_expert_mib` of
  them on the last GPU, the rest on the CPU).
- `tool/dspark_ref.py`: a numpy reference of the drafter that measures its acceptance offline over the engine's
  target rows (`FB_DSPARK_DUMP`).
- `tool/model_zip.py --update-mtp`: swaps an existing package's MTP group for its recipe's in place, rewriting only
  what follows it.

### Changed

- DeepSeek V4.1 Flash packages carry sirfyyn's Q2_K DSpark drafter (5.2 GB, Q8_0 dense weights) instead of
  Unsloth's MXFP4 one (8.0 GB): about the same acceptance, more of its experts on the GPU, a smaller DRAM copy. The
  packages on the Hub were updated in place; a package downloaded before keeps its drafter and still runs.
- `tool/model_zip.py` checks a finished archive's layout and its small entries, not every tensor's SHA-256 again (the
  hashes are of the bytes it wrote), and does not hash an aria2 download a second time.
- DeepSeek V4.1 Flash: a stream's few CPU-side experts each split over up to 16 workers, as QFN's: one stream of Q2
  decodes at 12.0 tok/s instead of 8.2 on a 4090 + 3090.
- DeepSeek V4.1 Flash snapshots keep the compressor state of a few groups (and DSpark's window): older ones are
  ignored.

### Fixed

- QFN's chained MTP drafts (`mtp_depth` above 1): the chain's row copies ran once while its CUDA graph was recorded
  and never in replays, so every draft after the first came from stale rows; they are kernels now.

## [0.1.0] - 2026-11-24

The first release.

### Added

- **Models**: Qwen3.8 Flash Next (`qfn`), Qwen3.8 27B (`27b`), Qwen3.5 9B (`9b`) and DeepSeek V4.1 Flash 1017
  (`dsf`), each in Q2, Q3 and Q4 packages on the Hugging Face Hub: one uncompressed ZIP per quant with the GGUF's
  tensors as they are, the MTP layer, the vision encoder, the tokenizer and the chat template.
- **DeepSeek V4.1 Flash 1017**: hyper-connections, compressed and indexed latent attention with attention sinks, the
  decoder skipped far from a long prompt's end, Engram n-gram tables through a DRAM row cache, experts streamed
  through a DRAM cache sized to the machine, DeepSeek-ViT vision, DSML tool calls with streamed arguments.
- **Engine**: pipeline stages over 1-4 GPUs, several steps in flight, continuous batching of decode tokens and prompt
  chunks, CUDA graphs, MTP speculative decoding (the Qwen models), NUMA-aware CPU experts (SSE4.2 through AVX-512
  VNNI), demand upload of experts.
- **Memory**: paged KV cache with timeslicing under load, prefix snapshots in DRAM and on disk that share their KV
  pages, contexts up to 1M tokens (static YaRN), sparse indexer attention.
- **API**: OpenAI-compatible `/v1/chat/completions` (streaming, reasoning, images, tool calls), `/v1/completions`
  (fill-in-the-middle), llama.cpp's `/infill`, `/v1/models`, `/health`.
- **Dashboard**: timeline of every lane, load, KV page table, live stream consoles, memory budgets, tensor viewer,
  settings, speed test.
- **Desktop app**: tray app and status window, package downloads (with torrents seeded by the Hub), automatic
  updates from GitHub releases, a per-user installer.
- **Tools**: GGUF packaging and publishing (`tool/model_zip.py`, `tool/model_publish.py`), reference goldens from
  llama-server (`tool/oracle.py`), a numpy reference of DeepSeek's forward pass (`tool/dsf_ref.py`), the same API
  benchmark against Flashbang or llama-server (`tool/bench_api.py`), the fbop and fbcu kernel libraries with their
  verifiers.

[Unreleased]: https://github.com/StuartRiffle/Flashbang/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/StuartRiffle/Flashbang/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/StuartRiffle/Flashbang/releases/tag/v0.1.0
