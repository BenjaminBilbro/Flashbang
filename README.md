# Flashbang

Flashbang is a local AI model server with built-in profiling tools. It's optimized for throughput with lots of concurrent agents.

![Inference timeline](./misc/big-page-detail-2s.gif)

On Windows, the server is an app that runs in the system tray. The dashboard and settings can be found at `http://127.0.0.1:11434` by default. The server is OpenAI-compatible and works with standard coding harnesses.

## Features

- Realtime scheduling dashboard
- Expert cache monitor/telemetry
- Paged KV cache
- Automatic prompt caching
- Splits layers across multiple GPUs
- Concurrency limited only by DRAM
- Speculative decoding, multiple steps
- Vision support
- Image generation, beside the language model or alone
- LoRAs for the image model, several at once, with a search of Civitai
- Long context (up to 1M) for supported models
- SIMD kernel variants for multiple intruction sets
- All common block compression formats
- N-gram streaming and caching
- Demand-loading of experts
- Can run models larger than memory

## Limitations

- Only specific packaged models are supported (list below)
- Only one language model and one image model can be loaded/served per instance of Flashbang
- Not widely tested, there are sure to be bugs

## Models

The following models are supported. Weights are on Hugging Face, with a range of sizes for each model. 

- **Qwen 3.8 Flash Next**, a 125B mixture-of-experts model. The experts the GPUs can't hold run on the CPU.
- **Qwen 4 35B A3B**, a 35B mixture-of-experts model of the same design, with 3B active.
- **DeepSeek V4.1 Flash 1017**, a 552B mixture-of-experts model. Its experts are streamed read from disk through a cache in DRAM.
- **GLM 5.3 Flash**, a 320B mixture-of-experts model with 18B active. The experts the GPUs can't hold run on the CPU.
- **Qwen 3.8 27B** and **Qwen 3.5 9B** are dense models that run on GPU only.
- **Inkling 2 Mini**, a 26B looping mixture-of-experts model, also runs on GPU only.

Every one of these packages also holds a community abliteration of its model (most refusals removed): a switch in the
model's settings (Refusal override), off by default, that takes effect at once.

One image model is supported, loaded beside any of them or alone:

- **FLUX 3 Image Klein**, text to image, about 5 GiB of VRAM (Q4) on one GPU. Its license allows non-commercial use,
  and commercial use only to those it calls Qualifying Users.

## Performance

Flashbang on a 128GB workstation with a 4090 and a 3090 (at 300W), using 44GB VRAM, was measured running:
- Qwen 3.8 Flash Next (Q3) at **132 tok/s**
- Qwen 4 35B A3B (Q4) at **301 tok/s**
- Qwen 27B (Q4) at **126 tok/s**
- GLM 5.3 Flash (Q2) at **14.6 tok/s**, most of its experts on the CPU (llama.cpp: 12.7)

![Model timings](./misc/timing-charts.png)

![Qwen 4 35B A3B scaling](./misc/qwen-35b-scaling-dflash2.png)

## Window into VRAM

The Memory page of the UI shows what is taking up space in VRAM, for example:

![Inference timeline](./misc/memory-view.png)

## One step of Qwen 3.8 Flash Next

This timeline shows one forward pass of QFN 3.8. 

![Inference timeline](./misc/annotated-step.png)

- The 48 layers are split across two GPUs, and you can see when processing moves from the first to the second.
- N-grams are too large to fit in memory, so they are loaded from disk at the start of every step.
- The most commonly used experts are kept in VRAM, but others must be handled by the CPU, which you can see in red above. In the meantime, the GPU is stalled.
- Hot DRAM experts are promoted to the cache over time, asynchronously.

## Getting started

For Windows (an NVIDIA RTX 30 series GPU or newer, driver 575 or newer):

1. Download `Flashbang-Setup-<version>.exe` from the [releases page](https://github.com/StuartRiffle/Flashbang/releases)
   and run it.
2. Flashbang starts in the system tray. Double-click the icon to open the status window, then click **Model** to open
   the dashboard's Model page.
3. Once the model is loaded, point your client at `http://127.0.0.1:11434/v1`. No API key is needed. The model name `local-model` always resolves to whichever language model is loaded, and `local-diffusion` to the image model.

With an image model loaded too, ask for a picture on the Chat page ("draw me a cat"): the language model writes the
prompt and calls the image model. Clients use `/v1/images/generations`. The order the two are loaded in does not matter:
loading the second starts the engine again and divides the memory between them.

LoRAs change what the image model draws: a style, a character. The Model page searches [Civitai](https://civitai.com)
for those made for FLUX 3 Klein and downloads them (many need a free account's API key), or put `.safetensors` files
into `loras` in the models folder. Switch on one or several and set how strongly each works: the next picture has
them. Each comes with a license of its own.

To have the same models loaded whenever Flashbang starts, turn on **Load models at start** on the Settings page.

Settings, logs and downloaded models are stored in `%LOCALAPPDATA%\Flashbang`.

For Linux, build and run the server as described below.

## The code

| Folder | Contents |
|---|---|
| `rt/` | The engine, in C++20 and CUDA: model loading, scheduling across GPUs and CPU threads, memory management, the GPU kernels for each model architecture, and the standalone test and benchmark modes. |
| `fe/` | The front end, in Rust: the HTTP API, tokenizers and chat templates, image decoding, the tray app and status window. It starts the engine and talks to it over shared memory. |
| `ui/` | The dashboard, plain HTML and JavaScript, served by the front end. |
| `cuda/` | fbcu, the GPU matrix-multiply kernels that work directly on quantized weights. |
| `src/` | fbop, the CPU matrix-multiply kernels for the same formats, with code paths from SSE4.2 up to AVX-512 and AMX. |
| `model/` | One header per supported model with its shape and defaults. |
| `tool/` | Scripts for building model packages, generating reference outputs, profiling, and the unit checks. |
| `installer/` | The Windows installer script. |

## Building

The easiest way to build the code is to have a coding agent do it.

On Windows you need CUDA 12.9, Visual Studio 2022 with the C++ tools, and Rust.

```
rt\build.bat          the engine (rt\flashbang.exe)
fe\build.bat          the front end and tray app (fe\flashbang-desktop.exe)
installer\build.bat   both of the above, then dist\Flashbang-Setup-<version>.exe (needs Inno Setup 6)
tool\checks.bat       unit checks
```

The engine also builds on Linux with CUDA 12 (`rt/build.sh`), and the front end with `cargo build --release` in
`fe/`; the tray app is Windows-only.

## More documentation

- [RUNTIME.md](RUNTIME.md) describes how the engine works: the models' forward passes, jobs and scheduling, memory,
  snapshots, kernels and the front end.
- [TUNING.md](TUNING.md) covers measuring and profiling, and changing kernels safely.
- [CHANGELOG.md](CHANGELOG.md) lists what changed in each release.
- [cuda/README.md](cuda/README.md) and [src/README.md](src/README.md) document the two kernel libraries.
- [AGENTS.md](AGENTS.md) has notes for coding agents working on this repository.

## License

MIT, see [LICENSE](LICENSE). The model packages are not part of this repository; each one carries its own model's
license.
