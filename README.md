# Flashbang

Flashbang is an AI model server with built-in profiling tools. It's intended for local workstation use, and optimized for throughput with lots of concurrent agents.

![Inference timeline](./misc/big-page-detail-2s.gif)

The engine is C++/CUDA with SIMD support, and the server is written in Rust. It is not based on existing code. 

On Windows, the server is an app that runs in the system tray. The dashboard and settings can be found at `http://127.0.0.1:11434` by default. The server is OpenAI-compatible and works with standard coding harnesses.

## Features

- Realtime scheduling dashboard
- Expert cache monitor/telemetry
- Paged KV cache
- Automatic prompt caching
- Splits layers across multiple GPUs
- Concurrency limited only by DRAM
- Speculative decoding, multiple steps
- Vision support for all models
- Image generation, served alongside the language model or alone
- LoRAs for image models, several at once, with civit.ai search/download
- Long context (up to 1M) for supported models
- SIMD kernel variants for multiple intruction sets
- All common block compression formats
- N-gram SSD streaming and DRAM caching
- Demand-loading of experts, adaptive cache
- One-click abliteration for all models
- Optional tail-skip if you're that kind of person
- Prototype residual stream visualization
- Runs models larger than memory

## Limitations

- Only specific packaged models are supported (full list below)
- Only one language model and one image model can be loaded/served per instance of Flashbang

## Models

The following models are supported. Weights are on Hugging Face, with a range of sizes for each model. Vision and speculative drafters are bundled for each.

- **Qwen 3.8 Flash Next**, a 125B mixture-of-experts model. The experts the GPUs can't hold run on the CPU.
- **Qwen 4 35B A3B**, a 35B mixture-of-experts model of the same design, with 3B active.
- **DeepSeek V4.1 Flash** (the 1214 release), a 552B mixture-of-experts model. Its experts are streamed read from disk through a cache in DRAM.
- **GLM 5.3 Flash**, a 320B mixture-of-experts model with 18B active. The experts the GPUs can't hold run on the CPU.
- **Qwen 3.8 27B** and **Qwen 3.5 9B** are dense models that run on GPU only.
- **Inkling 2 Mini**, a 26B looping mixture-of-experts model, also runs on GPU only.
- **Mistral 5 Nano**, a 95B mixture-of-experts model with 7B active parameters. The experts the GPUs can't hold run on the CPU.

All models include abliterated versions that can be activated by toggling "refusal override" in the model settings.

## Performance

Good things:
- Flashbang's time-to-first-token is a fraction of other engines tested, especially for small prompts.
- Flashbang now has higher decoding throughput than Strata (!) under heavy load (more than 4 concurrent streams). So it scales well.

Less good:
- Flashbang is still slower than Strata for single streams
- ...and much slower for prefill (this is the big one)

Baby steps. There is more work to do here. 

![Model timings](./misc/timing-charts-2.png)

## Window into VRAM

The Memory page of the UI shows what is taking up space in VRAM, for example:

![Inference timeline](./misc/memory-view.png)

## Residual viewer (EXPERIMENTAL)

This is an attempt to visualize the internal thinking of a running model. It does not use the output text, it works by projecting its residual state of the language model into the latent space of an image diffusion model and rendering it directly. This can give a general impression of what the model is thinking about. It works better on some topics than others. Consider this a work in progress.

![Model timings](./misc/clock-work.png)

Only the Qwen models and Mistral 5 Nano are supported so far, Mistral 5 Nano only with FLUX 3 Image Klein. To see the residual viewer in the dashboard, load one of them and an image model at the same time. 

## One step of Qwen 3.8 Flash Next

This timeline shows one forward pass of QFN 3.8. 

![Inference timeline](./misc/annotated-step.png)

- The 48 layers are split across two GPUs, and you can see when processing moves from the first to the second.
- N-grams are too large to fit in memory, so they are loaded from disk at the start of every step.
- The most commonly used experts are kept in VRAM, but others must be handled by the CPU, which you can see in red above. In the meantime, the GPU is stalled.
- Hot DRAM experts are promoted to the cache over time, asynchronously.

This is what a single stream looks like running (click to play the animated GIF if it's not moving):

![QFN in motion](./misc/timeline-snap.gif)

Under heavy load multiple "waves" of active streams run concurrently, and fill each others gaps:

![QFN in motion](./misc/timeline-busy2.gif)

## Image generation

Flashbang also supports image diffusion, with two models so far:

- **FLUX 3 Image Klein**, text to image, about 5 GiB of VRAM (Q4) on one GPU.
- **MOSS-Image**, text to image, about 5 GiB of VRAM (Q4) on one GPU.

You can have an LLM and an image model loaded at the same time. Flashbang will serve both with OpenAI compatible endpoints.

There is general LoRA support for the image diffusion model too, and an interface to search/download compatible ones from [civit.ai](civit.ai). LoRAs apply globally to all clients using the image generation API.

![Model timings](./misc/flux-catalog.png)



## Getting started

For Windows (an NVIDIA RTX 30 series GPU or newer, driver 575 or newer):

1. Download `Flashbang-Setup-<version>.exe` from the [releases page](https://github.com/StuartRiffle/Flashbang/releases)
   and run it.
2. Flashbang starts in the system tray. Double-click the icon to open the status window, then click **Model** to open
   the dashboard's Model page.
3. Once the model is loaded, point your client at `http://127.0.0.1:11434/v1`. No API key is needed. The model name `local-model` always resolves to whichever language model is loaded, and `local-diffusion` to the image model.

Image clients use `/v1/images/generations`; the image models are on the dashboard's Diffusion page.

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
