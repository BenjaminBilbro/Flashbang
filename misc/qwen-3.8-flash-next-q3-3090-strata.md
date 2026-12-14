# Qwen 3.8 Flash Next Q3 on one RTX 3090: Flashbang against Strata

Flashbang and Strata on the same GGUF (ISTA-DASLab's GSQ-RCO IQ3_S) on one RTX 3090, without drafting on either side. The charts
are the runs of 2026-12-14: Flashbang 0.14.0 and Strata 0.2.29 (Control 0.1.78, engine 0.1.73) on writing tasks of many kinds, 1 to
8 streams, the most that Strata decodes at once on one GPU. Below them the runs of 2026-12-11: near-identical stories, code with
longer prompts, long prompts, 16 streams, and each engine's drafters.

Where each stands: Strata decodes faster at 1 and 2 streams (1.6 times) and at 4 (1.16 times); start to finish it leads by 1.4 times
at 1 and 2 streams, the two are level at 4, and at 8 Flashbang is ahead by 18% (decoding by 3%). On these short prompts a reply of
Flashbang's starts sooner at every load: in half the time at 1, 4 and 8 streams, 11% sooner at 2. That turns with the prompt's
length, between 160 and 330 tokens: at 2.2K Strata starts after 2.4 s against 4.3 s, and at 32K after 12.7 against 82.9 (below).

<picture><source media="(prefers-color-scheme: dark)" srcset="qwen-3.8-flash-next-q3-3090-strata-start-to-finish-dark.png"><img src="qwen-3.8-flash-next-q3-3090-strata-start-to-finish.png" alt="Tokens a second for all streams, start to finish"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="qwen-3.8-flash-next-q3-3090-strata-first-token-dark.png"><img src="qwen-3.8-flash-next-q3-3090-strata-first-token.png" alt="Seconds to the first token by streams"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="qwen-3.8-flash-next-q3-3090-strata-decoding-dark.png"><img src="qwen-3.8-flash-next-q3-3090-strata-decoding.png" alt="Tokens a second while every stream decodes"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="qwen-3.8-flash-next-q3-3090-strata-prompt-length-dark.png"><img src="qwen-3.8-flash-next-q3-3090-strata-prompt-length.png" alt="Seconds to the first token by prompt length"></picture>

## Writing tasks, 2026-12-14

Tokens a second for all streams, the mean of the rounds (6 at one stream, 4 otherwise); the first token is the median of a round's
streams, averaged over the rounds. Start to finish: all tokens over the time from the requests to the last reply's end, prompt
processing included. While decoding: from the last stream's first token to the first full reply's end. 48 tasks (letters, essays,
scenes, reports, explanations) of about 45 prompt tokens, 512 generated:

| streams | Flashbang, start to finish | Strata, start to finish | Flashbang, while decoding | Strata, while decoding | Flashbang, first token | Strata, first token |
|---|---|---|---|---|---|---|
| 1 | 41.9 | **60.4** | 43.5 | **67.4** | **0.5 s** | 0.9 s |
| 2 | 51.0 | **73.7** | 54.6 | **86.3** | **1.4 s** | 1.6 s |
| 4 | 87.1 | **88.7** | 94.3 | **109.0** | **1.2 s** | 2.8 s |
| 8 | **106.2** | 90.1 | **113.2** | 110.0 | **2.4 s** | 4.9 s |

The time to the first token of one prompt of source code at a time, the mean of 4:

| prompt tokens | 73 | 101 | 160 | 327 | 631 | 1,273 | 2,217 |
|---|---|---|---|---|---|---|---|
| Flashbang | **0.92 s** | **0.87 s** | **1.01 s** | 1.50 s | 1.90 s | 2.72 s | 4.32 s |
| Strata | 1.12 s | 1.09 s | 1.17 s | **1.35 s** | **1.63 s** | **1.94 s** | **2.41 s** |

Strata copies the experts a prompt needs and the GPU lacks to it, once per chunk of up to 32K tokens: a cost that hardly grows with
the prompt. Flashbang's CPU computes them, in steps of 256 tokens that several streams' prompts share: little work for a short
prompt, much for a long one.

Flashbang at 16 streams (a slot each) gained nothing over 8 on these tasks: 104 tok/s start to finish and 111 while decoding, the
first token after 3.9 s, measured beside other programs' work. Strata answers 8 and queues the rest.

The setup, settings and warm-up are those below, both engines at below normal priority. A round counts only if the machine's other
programs used fewer than 2 of its 32 logical CPUs meanwhile; 5 of 97 did not and ran again after the others. Every round, tok/s:

| streams | Flashbang, start to finish | Strata, start to finish | Flashbang, while decoding | Strata, while decoding |
|---|---|---|---|---|
| 1 | 37.5, 43.0, 42.5, 40.5, 40.5, 47.5 | 55.6, 61.4, 61.0, 61.5, 59.2, 63.5 | 38.7, 44.5, 44.1, 41.8, 41.9, 49.7 | 61.9, 68.7, 68.0, 68.1, 66.3, 71.6 |
| 2 | 43.4, 51.4, 56.3, 53.0 | 68.3, 74.5, 77.8, 74.3 | 47.0, 55.0, 60.2, 56.2 | 79.7, 87.4, 90.3, 88.0 |
| 4 | 80.6, 90.3, 88.1, 89.4 | 82.8, 93.9, 88.1, 90.0 | 87.2, 97.9, 95.2, 96.7 | 101.8, 116.1, 107.4, 110.6 |
| 8 | 107.9, 113.8, 106.6, 96.3 | 91.2, 96.3, 92.3, 80.7 | 115.2, 121.8, 114.2, 101.8 | 115.1, 118.1, 110.8, 96.0 |

# The runs of 2026-12-11

Flashbang at f3ee75d (between 0.10.1 and 0.11.0, whose engine adds only the patch packages) and the same Strata.

Where each stands: Strata is faster for one stream (prose 1.3 times, code 1.7, without drafting; 1.45 and 2.0 with each engine's
best drafter) and reads prompts 4.8 to 6.5 times as fast, so it leads on long prompts at every load. Flashbang is level at 2 and
4 streams of short prompts and ahead from 8 (+26%, +14% against Strata's drafting): at 16 streams it answers each stream at once
(16 slots) while Strata answers 8 and queues the rest, 185 against 121 tok/s for all streams, the first token after 3.4 s
against 22.5 s.

## No drafting

Tokens a second for all streams, the mean of the rounds (4 at one stream, 3 otherwise); the first token is the median of a round's
streams, averaged over the rounds. Start to finish: all tokens over the time from the requests to the last reply's end, prompt
processing included. While decoding: from the last stream's first token to the first full reply's end.

Prose (stories, about 60 prompt tokens):

| streams | Flashbang, start to finish | Strata, start to finish | Flashbang, while decoding | Strata, while decoding | Flashbang, first token | Strata, first token |
|---|---|---|---|---|---|---|
| 1 | 50.1 | **65.6** | 52.1 | **74.1** | **0.4 s** | 0.9 s |
| 2 | 80.6 | **82.5** | 86.0 | **100.2** | **0.8 s** | 1.7 s |
| 4 | **109.5** | 109.4 | 119.8 | **144.9** | **1.3 s** | 3.0 s |
| 8 | **144.8** | 114.9 | **160.3** | 157.3 | **2.7 s** | 6.0 s |
| 16 | **185.3** | 120.9 | 207.6 | - | **3.4 s** | 22.5 s |

Code (`tool/coding_prompts.py`'s requests, about 1.3K prompt tokens):

| streams | Flashbang, start to finish | Strata, start to finish | Flashbang, while decoding | Strata, while decoding | Flashbang, first token | Strata, first token |
|---|---|---|---|---|---|---|
| 1 | 32.2 | **55.7** | 44.2 | **65.7** | 4.6 s | **1.4 s** |
| 2 | 41.4 | **54.6** | 65.2 | **81.9** | 9.0 s | **4.7 s** |
| 4 | 50.6 | **61.7** | 86.3 | **99.9** | 14.6 s | **7.9 s** |
| 8 | 47.4 | **59.9** | 77.7 | **99.5** | 26.4 s | **15.3 s** |
| 16 | 57.8 | **62.9** | 112.2 | - | **43.7 s** | 47.5 s |

Strata at 16 streams decodes 8 of them at a time, so it has no rate while every stream decodes. Asked for 16 slots on one GPU it
runs 8: `WARNING: --batch 16: a batch window holds at most 8 rows, so 8 slots` (the 16-stream rows; its 8-slot server gave 119.2
and 60.5 tok/s start to finish, the first token after 22.4 and 49.2 s).

## Prompts

One prompt of source code at a time, its tokens over the time to its first token, the mean of 3:

| prompt | Flashbang | Strata |
|---|---|---|
| 8K tokens | 436 tok/s (18.8 s) | **2,082 tok/s (3.9 s)** |
| 32K tokens | 394 tok/s (82.9 s) | **2,567 tok/s (12.7 s)** |

Flashbang reads a prompt in steps of 256 tokens and the CPU computes every expert its GPU lacks, so each step reads most of the
experts in RAM. Strata reads 32K tokens at a time and copies each layer's missing experts to the GPU once per chunk (its prompt
path borrows 10.85 GiB of its expert cache for that).

## With drafting

Tokens a second for all streams, start to finish / while decoding (prose, then code). Flashbang's defaults draft with the package's
DFlash2 drafter (incoai's, up to 7 drafts a step) and copied drafts while at most 8 streams run; Strata's single request drafts with
its Q4_0 copy of the same DFlash2 drafter (windows of up to 8 tokens) or its MTP layer (`--spec 4`), both with its copied (suffix
and lookup) drafts. Without drafting from the tables above for comparison.

| | Flashbang, prose | Strata, prose | Flashbang, code | Strata, code |
|---|---|---|---|---|
| 1 stream, no drafting | 50.1 / 52.1 | 65.6 / 74.1 | 32.2 / 44.2 | 55.7 / 65.7 |
| 1 stream, DFlash2 | 60.5 / 64.0 | 85.9 / 97.4 | 42.3 / 68.9 | 85.9 / 112.3 |
| 1 stream, MTP | 58.2 / 61.8 | 87.7 / 99.3 | 37.1 / 57.5 | 82.0 / 105.8 |
| 8 streams, no drafting | 144.8 / 160.3 | 114.9 / 157.3 | 47.4 / 77.7 | 59.9 / 99.5 |
| 8 streams, the defaults | 134.2 / 148.7 | 126.5 / 157.0 | 53.2 / 103.1 | 60.1 / 98.3 |
| 8 streams, MTP in each slot | | 105.5 / 130.4 | | 58.2 / 96.5 |
| 16 streams, the defaults | 143.5 / 158.4 | | 47.2 / 89.3 | |

Strata's defaults with several requests decode its batch slots without drafts and draft with the MTP while a request runs alone;
`--batch-mtp` (MTP in each slot) was slower here. Flashbang's drafting state (the drafter, and the extra recurrent-state buffers
of the slots that may draft) takes VRAM from its experts (below): a gain at one stream, mixed at 8 (prose -7%, code +12%), a loss
at 16 (-23% and -18%), where nothing drafts.

## Setup

- **Machine**: RTX 3090 (24 GB, power limit 300 W, no display attached, PCIe 4.0 x8: 13.4 GB/s measured by Strata), Ryzen 9
  5950X, 128 GB DDR4, Windows 10, NVIDIA driver 617.42. The machine's RTX 4090 ran the desktop and nothing else. One engine at a
  time, nothing else running on the GPUs or the CPU.
- **Weights**: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{1,2}-of-00002.gguf`; Flashbang's `Qwen-3.8-Flash-Next-Q3.flashbang.zip` is
  this GGUF. Strata read the same files (hard links) and its pack of them, prepared by its setup.
- **Flashbang**: `rt/flashbang.exe` built from f3ee75d behind the front end (`fe/flashbang-desktop.exe`), the shipped expert
  statistics (`installer/expert-stats.bin`) copied fresh for every run.
- **Strata**: 0.2.29 in its own folder, set up by its installer (`strata install -- --family qwen --model IQ3_S --gpu 1 --vision no`)
  and served with `strata serve --profile <run config> --parallel <slots>`; its engine from the release's signed feed, its DFlash2
  drafter by `strata drafting fetch` (incoai's, 1.21 GB, Q4_0 selector).

## Settings

Both: the 3090 alone, 8-bit KV (Flashbang e4m3, Strata int8), vision off, a context of 32K tokens for one stream and 16K a stream
from 2 streams, KV for every slot's full context, as many slots as streams (Strata at most 8).

- **Flashbang**: `--gpus 1 --kv-format e4m3 --vision 0 --kv-dram-mib 0 --kv-disk-days 0 --preload wait --kv-pages <slots x
  context / 128> --vram-limit-mib "" --reserve-mib "" --context <32768 or 16384> --slots <streams>` (the empty lists override the
  repository's `flashbang.yaml`, whose QFN values are for its 4090 + 3090). No drafting: `--mtp 0 --copy-drafts 0 --dflash 0`;
  MTP: `--dflash 0`.
- **Strata**: its setup's run config (`--expert-cache auto --prefill auto --kv int8`), with `STRATA_ROUTE_TAIL_SKIP=0` (its route
  tail skip, off by default since 0.2.17; checked in its log) and `STRATA_L3_PF=1` (an opt-in its documentation measured at +5.8%
  on a 3090 at PCIe 4.0 x8 with a 5950X; the same output). No drafting: no MTP layer, `--spec 2 --suffix-draft 0 --lookup-max-t 0`
  (none drafted: 0 drafts in every request of its log); DFlash2: `"drafting": "dflash2"`; MTP: the setup's `--spec 4 --spec-min-p
  0.5 --mtp`; MTP in each slot: `--batch-mtp`. Its other approximations (`STRATA_ROUTE_PRIOR`, `STRATA_ROUTE_RESIDENT`) are off by
  default and stayed off.

```
flashbang-desktop --no-tray --port 11499 --model qfn-q3 -- <the settings above>
strata serve --profile <run config> --port 8090 --parallel <slots>
python tool/bench_api.py --url <server> --n <streams> --rounds <3 or 4> --max-tokens 512 [--prose]
python tool/bench_api.py --url <server> --prefill 8192,32768 --rounds 3
```

## Method

1. Start the engine and wait until it answers; warm up with 10 rounds of 2 requests of 256 tokens of prose and 4 of code (1 request
   at one stream), so both move the experts in use to the GPU.
2. Send N requests at once and wait for all of them; the next round takes the next N prompts. 512 generated tokens, greedy
   (`temperature 0`), thinking off, streamed; a random tag leads every round's prompts, so no run reuses another's prompt cache.
3. Prose, then code; one engine and configuration at a time, the server started fresh for each.

## Memory

Experts in VRAM, of 24576:

| | 1 slot, 32K | 2 slots, 16K | 4 slots | 8 slots | 16 slots |
|---|---|---|---|---|---|
| Flashbang, no drafting | 8,368 | 8,341 | 7,952 | 7,174 | 5,625 |
| Flashbang, DFlash2 | 7,690 | | | 5,574 | 4,043 |
| Flashbang, MTP | 7,199 | | | | |
| Strata, no drafting | 8,645 | 8,401 | 8,044 | 7,327 | 7,327 (8 slots) |
| Strata, DFlash2 / MTP | 8,226 / 8,096 | | | 6,787 (MTP alone) / 6,638 (in each slot) | |

At 8 streams 90 to 96% of prose's routings found their expert on the GPU and 77 to 84% of code's, in both engines (their logs);
the CPU computed the others, which sets the pace of decoding here. Strata pins its 46 GiB of experts in RAM (Task Manager shows
it as shared GPU memory) and locks the 26.8 GiB per-layer embedding table (the GGUF's second file) there; at its start it warned
that the Windows commit limit (RAM and page file) had about 10 GiB left.

## Every round

Start to finish, tok/s:

| | prose, Flashbang | prose, Strata | code, Flashbang | code, Strata |
|---|---|---|---|---|
| 1 | 43.3, 51.1, 52.4, 53.7 | 59.8, 67.4, 67.1, 68.2 | 25.3, 37.2, 32.8, 33.4 | 51.3, 60.2, 55.1, 56.4 |
| 2 | 72.4, 85.2, 84.1 | 75.9, 86.5, 85.3 | 36.9, 44.0, 43.2 | 56.1, 52.7, 55.0 |
| 4 | 103.0, 111.6, 114.0 | 101.4, 111.4, 115.4 | 43.8, 53.3, 54.7 | 61.2, 62.1, 61.7 |
| 8 | 137.0, 149.0, 148.3 | 107.1, 119.5, 118.1 | 40.6, 49.4, 52.2 | 60.8, 57.9, 61.0 |
| 16 | 181.6, 188.7, 185.7 | 115.8, 123.0, 123.8 | 56.6, 58.3, 58.6 | 62.4, 62.9, 63.2 |
