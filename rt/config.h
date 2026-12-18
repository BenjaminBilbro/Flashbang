#pragma once
// Settings: defaults, then the config file (flashbang.yaml next to rt/, or --config), then the running model's section
// of it, then the command line (--key value, dashes or underscores). The UI changes them through the front end (F_SET;
// with no engine running, --mode settings); every change is saved back to the file, a per-model setting (or one the
// model's section has) into that section.
// Classes: live (the next step uses it), drain (applied when nothing is in flight: memory is rebuilt and running
// sequences are prefilled again), restart (the engine process must restart).
#include "../src/std.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

struct Setting {
    string key;
    string val;       // its value now
    string def;       // its default
    string cls;       // live, drain or restart
    string group;     // its section in the file and the UI
    string type;      // int, bool, choice, list or str
    string choices;   // a choice's values, comma separated
    string help;
    string src = "default";   // where val came from: default, file, model (its section), cli or ui
    string saved;             // the file's value
    string run;               // its value when the engine started
    bool per_model = false;   // the UI saves it for the running model
};

inline string exe_path() {
    char b[4096] = {};
#ifdef _WIN32
    GetModuleFileNameA(nullptr, b, sizeof(b) - 1);
#else
    if (readlink("/proc/self/exe", b, sizeof(b) - 1) < 0)
        b[0] = 0;
#endif
    return b;
}

struct Config {
    string path;
    vector<Setting> all;
    vector<string> restart;                             // restart-class keys changed since the start
    int applied = 0;                                    // changes taken from the front end (its F_SET bodies)
    string model;                                       // the running model's id (model/models.h): its section applies
    std::map<string, std::map<string, string>> per;     // per model id: its section of the file

    Config() {
        // key, default, class, group, type, choices, help
        auto add = [&](const char* k, const char* v, const char* cls, const char* g, const char* t, const char* ch, const char* h) {
            all.push_back({ k, v, v, cls, g, t, ch, h, "default", v });
        };

        add("gpus", "", "restart", "Hardware", "list", "",
            "the GPUs to use, by number in nvidia-smi's order, e.g. 0,1 (empty: every one that runs the kernels, compute capability "
            "8.6 or later, and has at least a third of the largest one's memory)");
        add("head_gpu", "-1", "restart", "Hardware", "int", "",
            "the GPU of the last stage (the last layers, the lm head and the MTP layer); the pipeline visits the other GPUs first, "
            "the order split and the timeline's rows follow, while per-GPU lists stay by GPU number (-1: the last GPU)");
        add("split", "0", "restart", "Hardware", "list", "",
            "the first layer of each GPU after the first (head_gpu last), e.g. 24 for two GPUs, 12,24,36 for four (0: in "
            "proportion to a startup GEMV benchmark, the last GPU's share less the output head, a layer without experts as 0.6 of one; "
            "DSF at the layers where a stage may start)");
        add("vram_limit_mib", "", "drain", "Hardware", "list", "",
            "VRAM arena budget per GPU, MiB (0 or empty: available VRAM); experts shrink to fit, graphs and driver allocations use extra "
            "headroom");
        add("reserve_mib", "", "drain", "Hardware", "list", "",
            "VRAM excluded from startup arenas per GPU, MiB; CUDA graphs, driver allocations and the display consume this headroom "
            "(empty: auto, what the graphs of the GPU's layers may take and 128 MiB, or 2048 where a display is attached (1024 if "
            "the whole model fits, with room to spare), so that 1 GiB stays free for other programs; with an image model beside "
            "the language model at least that)");
        add("expert_mib", "", "drain", "Hardware", "list", "", "cap on the GPU expert cache per GPU, MiB (0 or empty: no cap)");
        add("workers", "0", "restart", "Hardware", "int", "",
            "CPU compute workers (-1: half the physical cores; 0: one per physical core, or every logical CPU with worker_affinity none; "
            "positive: custom count). Pinned modes use each selected core's last hyperthread");
        add("io_workers", "0", "restart", "Hardware", "int", "",
            "I/O workers for model reads, expert transfers and n-grams (0: auto, one per CPU compute worker; positive: custom count)");
        add("worker_affinity", "core", "restart", "Hardware", "choice", "core,none",
            "core: workers pinned to the selected cores' last hyperthread; none: workers are not pinned");
        add("slots", "0", "drain", "Memory and formats", "int", "",
            "sequences in VRAM at once (0: auto; about 1/8 of the smallest GPU's free VRAM, at most 32, where some experts stay on the "
            "CPU; else what fits with 4096 tokens of KV cache each, up to 64); more wait, taking turns a KV page at a time");
        add("context", "0", "restart", "Memory and formats", "int", "",
            "maximum tokens per sequence, prompt plus output (up to 1048576); enough KV pages for one full context are reserved (0: auto, "
            "32768 to 262144: the longest whose KV cache takes a tenth of the VRAM where some experts stay on the CPU, else that fits "
            "beside the weights and a few slots; less than 32768 only where that does not fit)");
        add("yarn_factor", "1", "restart", "Memory and formats", "str", "",
            "static YaRN context extension (1: off, 2: 524288 tokens, 4: about 1M); keep 1 within the native context");
        add("yarn_original", "262144", "restart", "Memory and formats", "int", "", "native context used by YaRN's frequency correction");
        add("kv_pages", "0", "drain", "Memory and formats", "int", "",
            "KV cache pages of 128 tokens, the same pages on every GPU; at least one full context whatever this says (0: auto, the VRAM "
            "the weights and slots leave; where some experts stay on the CPU up to 32 a slot in a tenth of the VRAM)");
        add("state_format", "bf16", "drain", "Memory and formats", "choice", "f32,f16,bf16",
            "GDN recurrent state, 36 layers x 48 heads x 128 x 128 a stream (113 MiB in f32, fixed: it does not grow)");
        // not f16: DSF's residual leaves its range (the first token's massive activations reach 285k)
        add("residual_format", "f32", "live", "Memory and formats", "choice", "f32,bf16",
            "the residual between GPUs at a stage boundary (bf16: half the PCIe bytes, slightly less exact)");
        add("kv_format", "f16", "drain", "Memory and formats", "choice", "f32,f16,bf16,e4m3",
            "KV cache elements (e4m3: FP8 without scales, half the bytes of f16; the Qwen models and Mistral 5 Nano, DeepSeek and Inkling use f16)");
        add("waves", "0", "restart", "Scheduling", "int", "",
            "steps in flight, each with its own workspaces: enough to keep every GPU busy (0: two per GPU, to fill the gaps of the CPU "
            "experts; DSF: about four in all, one per GPU on four; one for a dense model or when every expert fits); the running "
            "streams are spread evenly over them, but with 0 the Qwen MoE models' decoding ones share one per GPU while the CPU computes "
            "few of their experts");
        add("stage0_waves", "0", "live", "Scheduling", "int", "",
            "waves allowed in the first GPU's layers at once (0: the waves in use / the GPUs); more fill the gaps of one wave's CPU legs, "
            "fewer keep the waves pipelined over the GPUs");
        add("prefill_budget", "256", "live", "Scheduling", "int", "",
            "prompt tokens per step beside decoding sequences (256: no cap, but for GLM's longer steps, step_tokens)");
        add("step_tokens", "0", "restart", "Scheduling", "int", "",
            "GLM: tokens a step at most, 256 to 1024 (0: 1024 where the GPUs hold the whole model, else 256): a longer prompt chunk reads "
            "each expert's weights for more rows; above 256 a step also holds 128 rows with logits (drafts), not 64. Bigger workspaces");
        add("fp4_parts", "2", "restart", "Scheduling", "int", "",
            "NVFP4 experts on RTX 50 and RTX PRO Blackwell GPUs (an engine built with sm_120a code): their prompt steps multiply on the "
            "FP4 tensor cores, the activations as the sum of this many 4-bit parts (1: as NVIDIA's engines, faster in long steps; 2: "
            "about as exact as the 8-bit ones; 0: off, 8-bit activations)");
        add("prefill_workers", "0", "live", "Scheduling", "int", "",
            "while some stream decodes, only the last this many CPU workers take prompt work (0: all; decoding work always goes "
            "first); fewer: faster decoding beside a long prompt, a slower prompt. A prompt alone uses every worker");
        add("prefill_kernels", "2", "live", "Scheduling", "int", "",
            "while some stream decodes, at most this many of the prompts' kernels in flight on a GPU (0: no limit): a decoding "
            "step's kernel waits behind that many of them; more: a faster prompt, decoding slower beside it");
        add("drafts_first", "0", "live", "Scheduling", "int", "",
            "with dflash: the last GPU starts no other wave's layers between a step's head and its draft pass, so that the drafts, "
            "which the wave's next step needs, never wait behind them (0: auto, GLM; 1: every model; -1: off)");
        add("prefill_overlap", "3", "live", "Scheduling", "int", "",
            "a prompt's chunks in flight at once, each on an idle wave no other sequence calls home, chained per layer to the one before, "
            "so GPU work overlaps the CPU experts (1: one at a time)");
        add("graphs", "16", "drain", "Scheduling", "int", "",
            "prepare CUDA graphs through this token count at startup or drain (0: off); admission then closes, unavailable shapes launch "
            "directly; larger values cost startup time and memory");
        add("poll_spin_us", "5000", "live", "Scheduling", "int", "",
            "a GPU lane yields this long when nothing is ready, then naps (shorter costs speed: a step leaves few events to see)");
        add("poll_max_us", "4", "live", "Scheduling", "int", "",
            "longest nap of a GPU lane (0: never nap, a spinning core; Windows: under 500 sleeps ~28 us)");
        add("model", "Qwen-3.8-Flash-Next-Q3.flashbang.zip", "restart", "Model and server", "str", "",
            "the .flashbang.zip model package (one of model/models.h; a file name alone is looked for in FLASHBANG_MODEL_PATH, "
            "else .cache/flashbang/models in the home folder); a loose manifest.txt also works; none: image_model alone");
        add("abliterated", "0", "live", "Model and server", "bool", "",
            "take the refusal directions in the package (a community abliteration's) out of what the model's layers write, as it runs: it "
            "then answers most of what the stock model declines, with no built-in guardrails; replies on the way go on with the change");
        add("mtp", "1", "restart", "Model and server", "bool", "",
            "draft tokens with the model's bundled MTP layer (one a step, up to mtp_depth) or its DSpark drafter (a block of "
            "up to 5 a step for DeepSeek, 7 for Inkling), verified in the next step");
        add("dflash", "auto", "restart", "Model and server", "choice", "auto,0,1",
            "Qwen3.8 Flash Next, Qwen4 35B A3B and Qwen3.8 27B: draft with the package's DFlash2 drafter (incoai's, RadixArk's, "
            "z-lab's: 5 layers over the model's hidden states, a block of 7 drafts a step; on the last GPU 725 MiB and a 45 MiB "
            "context ring per drafting slot, the 35B's 514 and 11 MiB, the 27B's 1.25 GiB and 45 MiB) instead of its MTP layer; a "
            "step verifies those whose chance to stand (and every one before them) pays for its rows, up to mtp_depth (auto: Flash "
            "Next's, faster than MTP up to 4 streams, and the 35B's while Residual view is on, whose pictures read the drafter's "
            "inputs; the others' are faster writing code greedily, not prose, and the 35B's slower thinking or sampling: "
            "TUNING.md)");
        add("mtp_streams", "0", "drain", "Model and server", "int", "",
            "drafts only while at most this many streams run (QFN's and DeepSeek's drafts pay at light load; under load their GPUs are "
            "better used without), and that many slots keep what undoes a rejected draft: QFN's and Mistral 5 Nano's a second state "
            "buffer, a dense model's a log of its drafts (DSF: every slot may draft; 0: auto: 8, a dense model and Inkling 64, every "
            "load, GLM 1, Mistral 5 Nano 2)");
        add("mtp_depth", "0", "restart", "Model and server", "int", "",
            "MTP drafts a step at most (QFN and the dense models with a draft vocabulary, Mistral 5 Nano; up to 4): the MTP layer "
            "runs again on its own output for each further draft, which runs while the draft head is at least mtp_min_p sure of "
            "it; a QFN or Mistral 5 Nano chain slot (mtp_chain_streams) keeps a state buffer more per draft, a dense model's "
            "drafting slot 4 MiB (the 27B); the draft vocabulary's embeddings take 545 MiB on the last GPU for QFN, 1 GiB of RAM "
            "for the 27B, Mistral 5 Nano's whole vocabulary 0.8 GiB of RAM. With dflash: the DFlash2 drafts a step verifies at "
            "most (up to 7). 0: auto, MTP 1, 3 with the 27B and Mistral 5 Nano and, from 14 GB of VRAM on, with a 35B package "
            "that has Qwen's MTP layer of December 7, DFlash2 7");
        add("mtp_chain_streams", "0", "drain", "Model and server", "int", "",
            "verify more than a stream's first draft (chained MTP drafts with mtp_depth above 1, DFlash2's, copied ones) only "
            "while at most this many streams run, and with QFN and Mistral 5 Nano only in the first this many slots, which keep a "
            "state buffer per draft (the other drafting slots two); otherwise a step verifies a stream's first draft alone (the "
            "extra rows pay at light load; 0: auto: QFN 2 with dflash, 4 with mtp_depth set above 1, else 1; Mistral 5 Nano 2; a "
            "dense model 8, with dflash 16)");
        add("mtp_min_p", "0", "restart", "Model and server", "str", "",
            "the draft head's probability a chained MTP draft needs to run (mtp_depth above 1); DSF, Inkling and dflash: the "
            "chance that a draft and every one before it stand, for it to run (DeepSeek's by DSpark's confidence head, Inkling's "
            "and DFlash2's by how often drafts of its probability stood). 0: auto, 0.5, DFlash2 0.2, Inkling 0.3");
        add("copy_drafts", "7", "restart", "Model and server", "int", "",
            "Qwen3.8 Flash Next and Qwen4 35B A3B: up to this many drafts a step copied from the stream's own context (the "
            "prompt and its output so far: what followed the longest earlier match of its last tokens), in place of the "
            "drafter's where they are expected to bring more tokens a second; a step verifies those whose chance pays for its "
            "rows (one stream editing code: 1.5 - 1.9 times as fast; new code: -4% to +6%: TUNING.md). A chain slot "
            "(mtp_chain_streams) keeps a state buffer per draft (Flash Next 57 MiB in bf16, the 35B 32 MiB; 0: off)");
        add("mtp_expert_mib", "1024", "restart", "Model and server", "int", "",
            "DSF: VRAM on the last GPU for the DSpark drafter's hottest experts (the rest compute on the CPU from a DRAM copy of all "
            "of them, 4.2 GiB; -1: every one on the GPU)");
        add("mtp_q8", "0", "restart", "Model and server", "bool", "",
            "Qwen3.8 Flash Next: its MTP layer's bf16 matrices as Q8_0 copies (half their bytes; the drafts may change, the "
            "output does not: every draft is verified)");
        add("sample_candidates", "1", "restart", "Model and server", "bool", "",
            "QFN and the dense models: when every sampled row of a step samples from its best 256 logits with nothing adjusting them (greedy, or top_k "
            "1-256, no penalties or bias), the GPU picks each row's candidates and only those cross PCIe (the same samples)");
        add("mtp_head_q4", "0", "restart", "Model and server", "bool", "",
            "QFN: the MTP draft head (the draft vocabulary's rows of the lm head) as a Q4_0 copy (two thirds of its bytes; the "
            "drafts may change, the output does not)");
        add("vision", "1", "restart", "Model and server", "bool", "",
            "the bundled vision encoder: images in chat requests; its weights and workspace take VRAM from its GPU (vision_gpu): from "
            "QFN's expert cache, from a dense model's slots");
        add("vision_max_tokens", "1024", "restart", "Model and server", "int", "",
            "the largest image, in tokens (2 x 2 patches of 16 pixels each; Inkling's of 20, GLM's of 14); the front end scales bigger ones down");
        add("vision_gpu", "-1", "restart", "Model and server", "int", "",
            "the GPU the vision encoder runs on, between that GPU's steps (-1: the one with the most SMs)");
        add("stats", "", "restart", "Model and server", "str", "",
            "routing statistics for the expert cache (empty: expert-stats.bin next to the model; other models than Qwen3.8 "
            "Flash Next: expert-stats-<id>.bin)");
        add("promote", "1", "live", "Model and server", "bool", "",
            "CPU policy: swap hot experts into the GPU cache alongside the steps (off: the same residency every run, for A/B tests)");
        add("tail_skip", "0", "live", "Model and server", "bool", "",
            "CPU policy: an expert that is not in VRAM is left out where no token of the step has it above the lightest three tenths of its "
            "experts (3 of Flash Next's 10, 2 of the others'), instead of computed on the CPU: less to wait for, the other experts' "
            "weights as they were. Only in steps without prompt tokens. It changes the output and may degrade its quality");
        add("image_model", "", "restart", "Image generation", "str", "",
            "the image model's package, loaded beside the language model or alone (one of model/models.h's; empty: none), found as model is");
        add("image_gpu", "-1", "restart", "Image generation", "int", "",
            "the GPU the image model runs on; it need not be one of gpus (-1: the one of them with the most SMs)");
        add("image_share", "25", "live", "Image generation", "int", "",
            "percent of its GPU's time an image gets while the language model runs there (1 to 100); alone it gets all of it");
        add("dream", "0", "live", "Image generation", "bool", "",
            "Residual view, an experiment: pictures of the language model's internal state while it replies, of one reply at a time, on the "
            "image model's GPU, within image_share");
        add("dream_mode", "snapshots", "live", "Image generation", "choice", "snapshots,blended",
            "dream's pictures: a new one each time, or each painted on the last one (blended; when their layout stops changing, one "
            "from noise alone)");
        add("dream_follow", "newest", "live", "Image generation", "choice", "newest,longest",
            "which reply dream follows, of those past their prompts: the newest, or the one with the most tokens; a stream chosen on the "
            "Dashboard goes first");
        add("dream_follow_end", "1", "live", "Image generation", "bool", "",
            "dream stays with a reply to its end before it follows another (off: it changes as soon as dream_follow says another)");
        add("dream_size", "256", "live", "Image generation", "choice", "256,384,512,768,1024",
            "dream's pictures, pixels a side (image_max_mp at most)");
        add("dream_steps", "4", "live", "Image generation", "int", "",
            "denoising steps of a dream picture (1 to 50; MOSS-Image takes a distillation LoRA's own while one is in force, and "
            "without one needs 8 or more)");
        add("dream_noise", "98", "live", "Image generation", "int", "",
            "dream_mode blended: the noise the last picture gets before it is painted on, percent: less changes less (1 to 100)");
        add("dream_seed", "new", "live", "Image generation", "choice", "new,same",
            "dream's noise: new for each picture, or the same for all of a reply's, so that only the model's state changes them "
            "(snapshots; blended pictures take new noise each, since the same noise painted on again and again becomes part of the picture)");
        add("dream_gain", "1.5", "live", "Image generation", "str", "",
            "how far a dream picture goes from the average one: 0, every picture is that one; 1, as the projection says; more exaggerates it "
            "(0 to 5; MOSS-Image without a projection: each row that many times as far from the mean of the picture's "
            "rows)");
        add("dream_tokens", "72", "live", "Image generation", "int", "", "a dream picture's tokens: the reply's last ones (1 to 72)");
        add("dream_no_text", "2.5", "live", "Image generation", "str", "",
            "how far dream's pictures are pushed away from lettering, which the model's state otherwise mostly becomes (0 to 5; 0: not "
            "at all)");
        add("dream_map", "", "restart", "Image generation", "str", "",
            "the projection for dream: a file fitted for this language model (the 35B and Flash Next: with dflash) and this image "
            "model (empty: residual-view-<language model>-<image model>.bin beside the image model's package, the app's download, "
            "if it is there and a language model runs); "
            "as much VRAM as the file on the image model's GPU");
        add("image_max_mp", "1.6", "restart", "Image generation", "str", "",
            "the largest image, in megapixels of 1024 x 1024 (0.25 to 4): its workspace takes about 800 MiB of VRAM a megapixel");
        add("image_loras", "", "restart", "Image generation", "str", "",
            "a file that lists the image model's LoRAs to start with (rt/lora.h; the front end writes it from the Diffusion page's; empty: none)");
        add("expert_policy", "cpu", "restart", "Caches", "choice", "cpu,upload,hybrid",
            "QFN experts the GPU cache misses: computed on the CPU, uploaded to the GPU on demand, or uploaded only for steps with a "
            "long prompt segment (hybrid)");
        add("expert_preload_all", "0", "restart", "Caches", "bool", "",
            "load every expert into immutable DRAM before serving, bypassing expert_dram_mib and its cache (off by itself when they "
            "do not fit in RAM beside a reserve)");
        add("expert_upload_min", "128", "restart", "Caches", "int", "",
            "tokens in one prompt segment to use expert_prefill_rows when set; hybrid policy also requires this length before uploading");
        add("expert_upload_rows", "1", "restart", "Caches", "int", "",
            "upload/hybrid: minimum routed rows per missing expert to upload it; smaller experts compute on CPU (1: upload every miss)");
        add("expert_prefill_rows", "0", "restart", "Caches", "int", "",
            "upload/hybrid: override expert_upload_rows for steps with a prompt segment at least expert_upload_min tokens long (0: use "
            "expert_upload_rows)");
        add("expert_host_copies", "0", "restart", "Caches", "bool", "",
            "upload/hybrid: keep uploaded experts in the DRAM cache and skip copying evictions back while their host copy remains (uses "
            "expert_dram_mib for both GPU and CPU experts; ignored with expert_preload_all)");
        add("ipc", "", "restart", "Model and server", "str", "",
            "the front end's shared-memory session (set by the front end; empty: no front end)");
        add("direct_io", "1", "restart", "Caches", "bool", "",
            "read the model files and read / write the KV disk cache bypassing the OS file cache, so only the caches below hold data in "
            "RAM");
        add("expert_dram_mib", "-1", "live", "Caches", "int", "",
            "DRAM cache of expert bundles, MiB in all, split evenly over CPU domains (CPU policy: a prompt's misses evict the lowest DRAM "
            "scores, decode's the least recent, and a promotion's demoted expert comes back from the GPU); expert_host_copies also retains "
            "uploaded experts here (0: read misses from the file; -1: auto, every CPU expert as far as RAM allows beside the other "
            "caches, an auto kv_dram_mib making way down to 1 GiB, and a reserve of an eighth of RAM, at least 16 GiB or a quarter of "
            "a smaller RAM; ignored with expert_preload_all)");
        add("ngram_dram_mib", "-1", "restart", "Caches", "int", "",
            "DRAM cache of n-gram table rows, MiB (0: read from the file every time; -1: auto, 1/32 of RAM, 512 to 4096); with a preload "
            "and room for the whole table, the table itself");
        add("preload", "background", "restart", "Caches", "choice", "off,background,wait",
            "fill the expert DRAM cache and the n-gram table if it fits whole (background: while serving with CPU policy, the expert "
            "reads waiting while a step's are in flight; upload/hybrid wait; wait: before serving); expert_preload_all always waits "
            "independently");
        add("cpu_domains", "numa", "restart", "Caches", "choice", "numa,l3,one",
            "each layer's CPU experts dealt over CPU domains (expert mod domains), each with its workers and DRAM cache: one per NUMA "
            "node, one per L3 cache (a Ryzen's CCDs), or one");
        add("kv_dram_mib", "-1", "live", "Caches", "int", "",
            "DRAM LRU of stream snapshots (recurrent state and KV pages at the end of a prompt or a stream; a KV page is stored once "
            "for every snapshot that shares it), MiB; a request that starts with a snapshot's tokens resumes there (-1: auto, 1/16 of "
            "RAM, 1024 to 16384, less what an auto expert_dram_mib needs to hold every CPU expert, down to 1024)");
        add("kv_dir", "", "restart", "Caches", "str", "",
            "folder of the KV disk cache, a file per snapshot and per KV page, safe to delete at any time (empty: flashbang-kv in the "
            "temp folder)");
        add("kv_disk_days", "7", "live", "Caches", "int", "",
            "snapshot and page files on disk older than this are deleted, a page's age from its last use (0: no KV disk cache)");
        add("kv_disk_gib", "64", "live", "Caches", "int", "",
            "the most the KV disk cache holds, GiB (checked at most once a minute); the oldest files go first");
        add("kv_min_tokens", "256", "live", "Caches", "int", "",
            "snapshots only of streams at least this long (0: no automatic end snapshots); explicit cache points (chat and code "
            "completion) are kept whatever their length");
        add("reasoning_budget", "auto", "live", "Chat", "choice", "off,auto,percent,custom",
            "the most of a chat reply's output limit the model's reasoning may take; past it the reasoning is closed, so the reply "
            "still answers (auto: 25% at low reasoning effort, 50% at medium, 75% at high; percent: reasoning_budget_percent; "
            "custom: reasoning_budget_levels); a request's reasoning_budget_tokens overrides it");
        add("reasoning_budget_percent", "50", "live", "Chat", "int", "", "percent: the reasoning budget, percent of the output limit");
        add("reasoning_budget_levels", "25,50,75", "live", "Chat", "list", "",
            "custom: the reasoning budget at low, medium and high reasoning effort, percent of the output limit");

        // what describes the model rather than the machine or the clients: its GPUs and memory, formats, drafts and images
        // (the Model page; the rest is the Settings page's)
        for (const char* k : { "gpus", "head_gpu", "split", "vram_limit_mib", "reserve_mib", "expert_mib", "slots", "context", "yarn_factor",
                               "yarn_original", "kv_pages", "state_format", "residual_format", "kv_format", "waves", "stage0_waves", "step_tokens", "graphs",
                               "mtp", "dflash", "mtp_streams", "mtp_depth", "mtp_chain_streams", "mtp_min_p", "copy_drafts", "mtp_expert_mib",
                               "mtp_q8", "mtp_head_q4", "vision", "vision_max_tokens", "vision_gpu", "expert_policy", "expert_preload_all",
                               "expert_dram_mib", "ngram_dram_mib", "preload", "abliterated", "tail_skip" })
            find(k)->per_model = true;
    }

    // keys with dashes or underscores
    static string norm(string k) {
        for (auto& c : k)
            if (c == '-')
                c = '_';
        return k;
    }

    Setting* find(const string& k) {
        const string n = norm(k);
        for (auto& s : all)
            if (s.key == n)
                return &s;
        return nullptr;
    }

    // a setting's value as a string, an int, a bool, a list of ints, or its index in the choices
    const string& s(const string& k) { return find(k)->val; }

    int i(const string& k) { return atoi(s(k).c_str()); }

    bool b(const string& k) {
        const string& v = s(k);
        return v == "1" || v == "true" || v == "on" || v == "yes";
    }

    vector<int> list(const string& k) {
        vector<int> r;
        std::stringstream ss(s(k));
        for (string x; std::getline(ss, x, ',');)
            if (x.find_first_not_of(" ") != string::npos)
                r.push_back(atoi(x.c_str()));
        return r;
    }

    int choice(const string& k) {
        Setting* p = find(k);
        std::stringstream ss(p->choices);
        int n = 0;
        for (string x; std::getline(ss, x, ','); n++)
            if (x == p->val)
                return n;
        return 0;
    }

    // a value in canonical form, or "" with ok = false
    static string clean(const Setting& st, string v, bool& ok) {
        auto trim = [](string x) {
            const size_t a = x.find_first_not_of(" \t\"'"), b = x.find_last_not_of(" \t\"'");
            return a == string::npos ? string() : x.substr(a, b - a + 1);
        };

        v = trim(v);
        ok = true;
        if (st.type == "int") {
            char* e;
            strtol(v.c_str(), &e, 10);
            ok = !v.empty() && !*e;
        } else if (st.type == "bool") {
            ok = v == "0" || v == "1" || v == "true" || v == "false" || v == "on" || v == "off";
            v = v == "1" || v == "true" || v == "on" ? "1" : "0";
        } else if (st.type == "choice") {
            ok = ("," + st.choices + ",").find("," + v + ",") != string::npos;
        } else if (st.type == "list") {
            if (!v.empty() && v.front() == '[')
                v = v.substr(1);
            if (!v.empty() && v.back() == ']')
                v.pop_back();
            string o;
            std::stringstream ss(v);
            for (string x; std::getline(ss, x, ',');) {
                x = trim(x);
                if (x.empty())
                    continue;

                char* e;
                strtol(x.c_str(), &e, 10);
                ok &= !*e;
                o += (o.empty() ? "" : ",") + x;
            }

            v = o;
        }

        return v;
    }

    // src: "file", "cli" or "ui"
    bool set(const string& k, const string& v, const char* src) {
        Setting* p = find(k);
        bool ok;
        if (!p)
            return false;

        const string c = clean(*p, v, ok);
        if (!ok) {
            fprintf(stderr, "setting %s: bad value '%s'\n", k.c_str(), v.c_str());
            return false;
        }

        p->val = c;
        p->src = src;
        if (!strcmp(src, "ui") && !model.empty() && (p->per_model || per[model].count(p->key))) {   // for this model
            if (c == p->saved)
                per[model].erase(p->key), p->src = c == p->def ? "default" : "file";
            else
                per[model][p->key] = c, p->src = "model";
        } else if (src[0] != 'c') {
            p->saved = c;   // a command-line value lasts one run: the file keeps its own
        }

        return true;
    }

    void started() {
        for (auto& s : all)
            s.run = s.val;
    }

    // the settings that wait for a restart: changed since the start and not changed back (drain: those wait too)
    void pending(bool drain) {
        restart.clear();
        for (auto& s : all)
            if (s.val != s.run && (s.cls == "restart" || (drain && s.cls == "drain")))
                restart.push_back(s.key);
    }

    // "key: value" lines, # comments; "id:" alone starts model id's section, its lines indented
    void load() {
        std::ifstream f(path);
        string sec;
        for (string line; std::getline(f, line);) {
            const size_t h = line.find('#');
            if (h != string::npos && (h == 0 || line[h - 1] == ' '))
                line = line.substr(0, h);
            const size_t c = line.find(':');
            if (c == string::npos)
                continue;

            const bool indented = line[0] == ' ' || line[0] == '\t';
            string k = line.substr(0, c);
            k.erase(0, k.find_first_not_of(" \t"));
            k.erase(k.find_last_not_of(" \t\r") + 1);
            string v = line.substr(c + 1);
            if (!v.empty() && v.back() == '\r')
                v.pop_back();
            if (!indented)
                sec.clear();
            Setting* p = find(k);
            if (k == "gpus" && v.find('[') == string::npos) {   // a bare number is a count: the first that many
                const int n = atoi(v.c_str());
                v.clear();
                for (int i = 0; i < n; i++)
                    v += (i ? "," : "") + to_string(i);
            }

            if (!indented && !p && v.find_first_not_of(" \t") == string::npos)
                sec = k;
            else if (p && sec.empty())
                set(k, v, "file");
            else if (p) {   // a line of section sec
                bool ok;
                const string cv = clean(*p, v, ok);
                if (ok)
                    per[sec][p->key] = cv;
            }
        }
    }

    // a model's own defaults ("key value; .."), for the settings nothing else set (the file keeps them commented out)
    void model_defaults(const string& list) {
        std::istringstream in(list);
        for (string item; std::getline(in, item, ';');) {
            std::istringstream kv(item);
            string k, v;
            kv >> k >> v;
            if (Setting* p = find(k); p && p->src == "default")
                p->val = p->def = p->saved = v;
        }
    }

    // the running model's section over the file's values (not over the command line's)
    void use_model(const string& id) {
        model = id;
        for (auto& [k, v] : per[id])
            if (Setting* p = find(k); p && p->src != "cli")
                p->val = v, p->src = "model";
    }

    // a value as the file writes it
    static string yaml(const Setting& s, string v) {
        if (s.type == "list") {
            for (size_t p = 0; (p = v.find(',', p)) != string::npos; p += 2)
                v.replace(p, 1, ", ");
            return "[" + v + "]";
        }

        return s.type == "str" ? "\"" + v + "\"" : v;
    }

    // every setting with its help; those at their default commented out
    void save() const {
        std::ofstream f(path + ".tmp");
        f << "# Flashbang settings. The UI writes this file; a command-line flag (--key value) overrides\n"
             "# a setting for one run. live: the next step uses it; drain: applied when nothing is in flight (memory is\n"
             "# rebuilt, running sequences are prefilled again); restart: the engine restarts. A setting at its default is\n"
             "# written commented out, so a new default reaches it. A model's own values go in its section at the end\n"
             "# (qfn, 27b, 9b: model/models.h): the UI's Model page saves the per-model settings there for the model it runs.\n";
        string g;
        for (auto& s : all) {
            if (s.group != g)
                f << "\n# ---- " << (g = s.group) << "\n";
            f << "# " << s.help << " (" << s.cls << (s.per_model ? ", per model" : "") << (s.choices.empty() ? "" : "; " + s.choices)
              << ")\n" << (s.saved == s.def ? "# " : "") << s.key << ": " << yaml(s, s.saved) << "\n";
        }

        f << "\n# ---- Per model: a model's values over the ones above\n";
        for (auto& [id, kv] : per) {
            if (kv.empty())
                continue;

            f << id << ":\n";
            for (auto& s : all)
                if (auto it = kv.find(s.key); it != kv.end())
                    f << "  " << s.key << ": " << yaml(s, it->second) << "\n";
        }

        f.close();
        std::error_code ec;   // the old file stays until the new one is whole
        if (f)
            std::filesystem::rename(path + ".tmp", path, ec);
        if (!f || ec) {
            fprintf(stderr, "cannot write %s: the settings changed hold only until the engine stops\n", path.c_str());
            std::filesystem::remove(path + ".tmp", ec);
        }
    }

    // a JSON string's contents
    static string esc(const string& x) {
        string o;
        for (char c : x) {
            if (c == '"' || c == '\\')
                o += '\\';
            o += c;
        }

        return o;
    }

    // the settings for the UI
    string json() const {
        string j = "{\"path\":\"" + esc(path) + "\",\"model\":\"" + model + "\",\"restart\":[";
        for (size_t i = 0; i < restart.size(); i++)
            j += (i ? ",\"" : "\"") + restart[i] + "\"";
        j += "],\"applied\":" + to_string(applied) + ",\"items\":[";
        for (size_t i = 0; i < all.size(); i++) {
            const Setting& s = all[i];
            j += string(i ? "," : "") + "{\"key\":\"" + s.key + "\",\"value\":\"" + esc(s.val) + "\",\"default\":\"" + esc(s.def) +
                 "\",\"cls\":\"" + s.cls + "\",\"group\":\"" + s.group + "\",\"type\":\"" + s.type + "\",\"choices\":\"" + s.choices +
                 "\",\"help\":\"" + esc(s.help) + "\",\"src\":\"" + s.src + "\",\"per_model\":" + (s.per_model ? "true" : "false") +
                 "}";
        }

        return j + "]}";
    }
};

// {"key":"value", ...} with string values (what the front end sends)
inline vector<pair<string, string>> parse_flat_json(const string& j) {
    vector<pair<string, string>> r;
    vector<string> str;
    for (size_t i = 0; i < j.size(); i++) {
        if (j[i] != '"')
            continue;

        string x;
        for (i++; i < j.size() && j[i] != '"'; i++) {
            if (j[i] == '\\' && i + 1 < j.size())
                i++;
            x += j[i];
        }

        str.push_back(x);
    }

    for (size_t i = 0; i + 1 < str.size(); i += 2)
        r.push_back({ str[i], str[i + 1] });
    return r;
}
