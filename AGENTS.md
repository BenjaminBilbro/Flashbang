# Notes for agents

Read README.md for the map, then the RUNTIME.md sections your change touches; TUNING.md before measuring.

## Code

- Research code: simple, readable, compact. No docstrings; comment sparingly (a few words on non-obvious fields and
  structs). Minimal error checking. Group statements into paragraphs separated by blank lines; one struct field per
  line, or a couple of closely related ones. `.clang-format` holds the C++ layout.
- Standard containers, smart pointers, atomics and `function` are imported unqualified by `src/std.h`; algorithms
  stay `std::`.
- Edit surgically; do not refactor or reformat unasked. When behavior changes, update every comment, doc line and
  setting help text that described the old behavior. Docs state what is true now; no change logs.
- Measure before claiming a speedup; quote the command and conditions.
- Commit only when asked. No attribution lines in commits or pull requests (`Co-Authored-By: Claude`,
  `Claude-Session`, "Generated with Claude Code"); `.claude/settings.json` turns them off too.

## Build and check

- `rt\build.bat` builds `rt\flashbang.exe` (it cannot link while a `flashbang.exe` runs: stop it by process name).
  `rt\build.bat all` after changing `cuda/fbcu.cu`. `fe\build.bat` builds the front end; `cd fe && cargo test
  --release` tests it. Linux: `rt/build.sh`.
- One engine at a time per GPU set; check `nvidia-smi` before measuring.
- Every change: goldens in three modes (`--mode test`, `--incr 1`, `--batch 5`; with attention or indexer changes
  also long goldens). Refactors and scheduling changes: a bit-identical A/B of the old and new executable with
  pinned residency (TUNING.md §1). Unit checks: `tool\checks.bat`.
- QFN, the 27B and the 9B take different code paths (`rt/qfn.h`, `rt/dense.h`): check each model your change can
  reach.

## Adding a model

1. `python -I tool/gguf_peek.py <hf resolve url>`: metadata and tensor types from the GGUF header, no download.
2. Pin its GGUFs (revision, sha256) in `tool/model_sources.json`, a recipe per quant (`<id>-q2` / `-q3` / `-q4`,
   with the base model's license), a trusted abliteration under `abliterations` if there is one (its reader in
   `tool/abliteration.py`), and build the packages with `tool/model_zip.py`.
3. Add `model/<name>.h` and its entry in `model/models.h`. A new shape of the dense architecture needs nothing else;
   of QFN's, a shape struct (as `qfn::A3B`), its `QFN_OPS` line in `rt/ops.cu` and its `QfnArchT` branch at the end
   of `main()`; a new architecture needs its own `rt/<arch>.h` and a branch where `Arch` is dispatched.
4. Kernels need: GDN head size 128 with 16 k heads, attention head size 256, every 4th layer attention. Packages
   keep the GGUF's weight types, so every type it uses needs kernels (`src/common.h`, `cu_supported`; float weights
   through `op_gemvf`). `cu_quant` needs `M * K % 256 == 0`.
5. MTP: QFN's layer is a separate manifest in the package; a dense model's is its nextn layer. Vision: the
   mmproj's projection width must equal the model's width.
6. Goldens from llama-server (`tool/oracle.py --server`), the three test modes on each quant, bench, then the docs;
   `tool/model_publish.py` uploads the packages and adds them to `fe/catalog.json`.

A newer checkpoint of a model with the same shape: new sources in its recipes, the old packages' stem as `was` in its
header (they keep running, the Model page offers the update), a new Hub repository (released apps download from the old
one), `BASE` and `REPOS` in `tool/model_publish.py`.

An image model (RUNTIME.md 2.8): its recipe with `image`, `encoder` and `vae` sources, `model/<name>.h` with an
`ImageInfo` in `kImageModels`, a tagline in `ui/models.js`; a new architecture an `img::Model` of its own (as
`rt/flux.h`) and a branch in `img::open`. Keep its pieces near a millisecond: the language model's kernels wait behind
them. Check it with `--mode image` against its reference (TUNING.md 1), alone and beside a language model. Test images
are of cats.

## Traps

- **Windows macros**: short all-caps identifiers collide with `windows.h` (`OUT`, `P`).
- **Git Bash path conversion** rewrites `/X`-style arguments: `export MSYS_NO_PATHCONV=1`.
- **Patch scripts through shell heredocs** lose escapes: write them to files.
- **Snapshots**: a hybrid model's recurrent state exists only at positions it ran, so a reusable prefix must end at
  a prompt chunk boundary (what cache points do). Change `kv_fp` in `rt/main.cpp` whenever what a page or snapshot
  holds changes, so old snapshot files are ignored.
- **Code completion**: the model fills in worse with the FIM suffix in the prompt; keep it out unless a new
  measurement says otherwise.
- **Lane threads are never joined**: modes that finish exit through `std::_Exit`.
