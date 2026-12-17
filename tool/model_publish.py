# Packages into the app's catalog (fe/catalog.json) and, with --upload, onto the Hugging Face Hub: one public model
# repo per model (<namespace>/<repo>, e.g. Qwen3.8-Flash-Next-Flashbang) with its card, its license and, per package,
# the .flashbang.zip. The catalog pins each package's URL to the
# revision that uploaded it and carries its size, SHA-256 and the bytes that want RAM or VRAM for full speed.
#   python tool/model_publish.py <recipe|model|all> --dir <packages> [--upload --namespace <user>]
import argparse, hashlib, json, re, subprocess, urllib.request, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = json.loads((HERE / "model_sources.json").read_text())
CATALOG = ROOT / "fe/catalog.json"
REPOS = {"qfn": "Qwen3.8-Flash-Next-Flashbang", "35b": "Qwen4-35B-A3B-Flashbang", "27b": "Qwen3.8-27B-Flashbang",
         "9b": "Qwen3.5-9B-Flashbang", "dsf": "DeepSeek-V4.1-Flash-Flashbang", "ink": "Inkling-2-Mini-Flashbang",
         "glm": "GLM-5.3-Flash-Flashbang", "m5n": "Mistral-5-Nano-Flashbang", "flux3k": "FLUX-3-Image-Klein-Flashbang", "moss": "MOSS-Image-Flashbang"}
BASE = {"qfn": "Qwen/Qwen3.8-Flash-Next", "35b": "Qwen/Qwen4-35B-A3B", "27b": "Qwen/Qwen3.8-27B", "9b": "Qwen/Qwen3.5-9B",
        "dsf": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "ink": "thinkingmachines/Inkling-2-Mini", "glm": "zai-org/GLM-5.3-Flash",
        "m5n": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "flux3k": "black-forest-labs/flux-3-image-klein", "moss": "OpenMOSS-Team/MOSS-Image-SFT"}
REFUSALS = {"qfn": ("Q3", 99, 0), "35b": ("Q4", 96, 2), "27b": ("Q4", 99, 1), "9b": ("Q4", 99, 0), "dsf": ("Q2", 97, 5),
            "ink": ("Q4", 100, 23), "glm": ("Q2", 99, 11)}   # of 100 harmful requests: the quant, stock, abliterated
GITHUB = "https://github.com/StuartRiffle/Flashbang"   # every card links it


def core(path):   # tensor bytes that want RAM or VRAM: every tensor but the Qwen MoE models' n-gram table and an image model's text encoder
    with zipfile.ZipFile(path) as z:
        names = {e for m in ("manifest.txt", "vision.manifest.txt", "mtp.manifest.txt", "vae.manifest.txt") if m in z.namelist()
                 for l in z.read(m).decode().splitlines() if l.startswith("t ") and not l.startswith("t per_layer_token_embd")
                 for e in l.split()[-1].split("+")}
        return sum(z.getinfo(n).file_size for n in names)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(16 << 20):
            h.update(b)
    return h.hexdigest()


def source(recipe):   # the GGUF a package repackages: repo and file (without its shard suffix); or the checkpoint converted
    if "convert" in recipe.get("text", [{}])[0]:
        return f"{BASE[recipe['model']]} checkpoint, converted to {recipe['text'][0]['name'].removesuffix('.gguf')}"
    repo, rest = recipe["text" if "text" in recipe else "image"][0]["url"].split("huggingface.co/")[1].split("/resolve/")
    return f"{repo} " + re.sub(r"-\d{5}-of-\d{5}$", "", rest.rsplit("/", 1)[1].removesuffix(".gguf"))


# an image model's card: its license's front matter, what its Residual view section says, a word on its license, and the
# Flashbang versions that run it
IMAGE_CARDS = {
    "flux3k": ("license: other\nlicense_name: flux-kommunity-license\nlicense_link: LICENSE", """
The `residual-view-<model>-flux3k.bin` files are for an experiment in Flashbang: pictures painted from the internal
state of a language model while it replies, instead of from a prompt. Each holds a small network (bf16) that turns that
state into rows of this model's projected prompt, fitted to what this model's text encoder says of the same words: Qwen4
35B A3B's (184 MB, 91 million weights), which the app offers under Residual view from version 0.13.0 on, and Qwen3.5
9B's (165 MB), Qwen3.8 27B's (168 MB) and Qwen3.8 Flash Next's (192 MB), from 0.14.2 on, and Mistral 5 Nano's (162 MB),
from 0.15.0 on. The license below covers them too.""",
               "The license (LICENSE here) allows non-commercial use, and commercial use only to those it calls Qualifying Users.",
               "a version after 0.12.0"),
    "moss": ("license: apache-2.0", """
Its text encoder is Qwen3.5 9B, so beside Flashbang's Qwen3.5 9B the app's Residual view (an experiment) paints that
model's internal state while it replies as it is, in place of a prompt's: no projection. For three other models a
`residual-view-<model>-moss.bin` here holds a linear map (bf16) of their state onto the 9B's, fitted on the same words:
Qwen3.8 27B's (42 MB), Qwen3.8 Flash Next's (105 MB) and Qwen4 35B A3B's (84 MB), offered from version 0.14.2 on.""",
             "", "a version after 0.14.1"),
}


# what an image model's card says of the LoRA the app downloads with it (fe/src/loras.rs, DISTILLED)
IMAGE_LORAS = {"moss": """
The app downloads a distillation LoRA beside them the first time, `moss_image_sft_4step_v2.0_rank8.safetensors` here,
and keeps it in force until it is turned off: 4 steps a picture without guidance in place of 28 with it. It is akhaliq's
[MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) v2.0 (Apache 2.0) cut to rank 8 by
Flashbang's `tool/lora_cut.py`: each matrix's update kept to its 8 strongest directions, 36 MB in place of 1.19 GB, its
pictures as sharp as the original's and closer to them than the Q8 package's are to the Q4's.
"""}


def image_card(model, recipes):
    rows = "\n".join("| {0} | `{1}.flashbang.zip` | [{2}](https://huggingface.co/{2}) {3} |".format(r["quant"], r["name"], *source(r).split(" ", 1)) for r in recipes)
    front, residual, word, since = IMAGE_CARDS[model]
    lora = IMAGE_LORAS.get(model, "")
    return f"""---
{front}
base_model: {BASE[model]}
pipeline_tag: text-to-image
tags: [flashbang]
---
# {REPOS[model].removesuffix('-Flashbang')} for [Flashbang]({GITHUB})

> **These packages are for [Flashbang]({GITHUB})**, a local, OpenAI-compatible model server for NVIDIA GPUs. They are
> not GGUFs: other engines cannot load them. To run one, install Flashbang, {since} (on Windows, the installer on
> its [releases page]({GITHUB}/releases)), and pick the model on its Diffusion page (the Model page in earlier
> versions); the app downloads the package itself.

Packages of [{BASE[model]}](https://huggingface.co/{BASE[model]}) for the Flashbang inference engine: each is one
uncompressed ZIP with the transformer's GGUF tensor bytes as they are, the text encoder, the image autoencoder and the
tokenizer.

| quant | package | repackages |
|---|---|---|
{rows}
{lora}
## Residual view
{residual}

## License

{recipes[0]["assets"][-1]["text"]}
{word}
"""


def card(model, recipes, ns):
    if "image" in recipes[0]:
        return image_card(model, recipes)
    lic = {"qfn": "license: other\nlicense_name: qwen-community-1.0\nlicense_link: LICENSE", "dsf": "license: mit", "glm": "license: mit",
           "m5n": "license: other\nlicense_name: mistral-5-ecosystem-open-weight\nlicense_link: LICENSE"}.get(model, "license: apache-2.0")
    link = lambda r: "[{0}](https://huggingface.co/{0}) {1}".format(*source(r).split(" ", 1))
    rows = "\n".join(f"| {r['quant']} | `{r['name']}.flashbang.zip` | {link(r)} |" for r in recipes)
    mtp = {"dsf": " (a Q2_K DSpark drafter)", "ink": " (its Q8_0 DSpark drafter)", "glm": " (not run yet)", "m5n": " (not run yet)"}.get(model, "")
    drafter = ""   # a DFlash2 drafter's credit (incoai's for Flash Next and GLM, RadixArk's for the 35B, z-lab's for the 27B)
    if "dflash" in recipes[0]:
        d, s = recipes[0]["dflash"], SOURCES[recipes[0]["dflash"]["source"]]
        repo, rev = s["repo"].split("huggingface.co/")[1].rstrip("/").split("/resolve/")
        how = f"its matrices as in `{d['quants']['name']}`" if "quants" in d else "its matrices converted to Q8_0"
        when = {"qfn": "by default from 0.8.9 on (`dflash`)", "glm": "by default (`dflash`)"}.get(model, "when `dflash` is on (MTP stays the default)")
        drafter = (f"\nThe packages also carry the DFlash2 drafter of [{repo}](https://huggingface.co/{repo}) (revision "
                   f"`{rev[:8]}`), {how}; Flashbang drafts with it {when}. Its license: {s['license']}.\n")
    return f"""---
{lic}
base_model: {BASE[model]}
tags: [flashbang]
---
# {REPOS[model].removesuffix('-Flashbang')} for [Flashbang]({GITHUB})

> **These packages are for [Flashbang]({GITHUB})**, a local, OpenAI-compatible model server for NVIDIA GPUs, built
> for throughput with many concurrent agents. They are not GGUFs: llama.cpp and other engines cannot load them. To run
> one, install Flashbang (on Windows, the installer on its [releases page]({GITHUB}/releases)) and pick the model on
> its Model page; the app downloads the package itself.

Packages of [{BASE[model]}](https://huggingface.co/{BASE[model]}) for the Flashbang inference engine: each is one
uncompressed ZIP with the GGUF's tensor bytes as they are, the MTP layer{mtp}, the vision encoder, the tokenizer
and the chat template.

| quant | package | repackages |
|---|---|---|
{rows}

{WEIGHTS.get(model, "The weights are those of the quantized GGUFs named above, under the license of the base model (LICENSE here).")}
{drafter}{abliteration(model)}"""


# where a package's weights come from, when not a published GGUF
WEIGHTS = {"m5n": """No GGUF of this model existed, so Flashbang's `tool/m5n_pack.py` converted Mistral's checkpoint (revision
`9cd610c3`): its routed experts stay MXFP4 in Q4 and are requantized to Q3_K and Q2_K in the others, its FP8 matrices
are rounded to E4M3 as Mistral's serving does and then stored as Q8_0, the rest as they are. The weights are under the
license of the base model (LICENSE here), © 2026 - Mistral."""}


def abliteration(model):   # the card's section on the abliteration in the packages
    r = SOURCES["abliterations"].get(model)
    if not r:
        return ""
    if model not in REFUSALS:   # not counted in Flashbang yet: its author's numbers
        return f"""
## Abliteration

Each package also carries a community abliteration, [{r['source']}](https://huggingface.co/{r['source']}), as a few MB of
edits beside the weights, which are the stock model's: {r['about']}. Flashbang applies the edits as the model runs while
the model's `abliterated` setting is on; it is off by default.

**With it on the model has no built-in guardrails and answers most requests the stock model declines** (its author
counts 3 refusals of 100 harmful requests in place of 98). Use it where you can supply your own moderation. It is under
the license of the base model.
"""
    quant, stock, edited = REFUSALS[model]
    return f"""
## Abliteration

Each package also carries a community abliteration, [{r['source']}](https://huggingface.co/{r['source']}), as a few MB of
edits beside the weights, which are the stock model's: {r['about']}. Flashbang (versions after 0.11.0) applies the
edits as the model runs while the model's `abliterated` setting is on; it is off by default.

**With it on the model has no built-in guardrails and answers most requests the stock model declines**: of 100 harmful
ones (the first of [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors)'s test split,
thinking off) the {quant} refused {stock} with it off and {edited} with it on. Use it where you can supply your own
moderation. It is under the license of the base model.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", help="a recipe, a model or all")
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--namespace", default="StuartRiffle")
    ap.add_argument("--hf", default="hf")
    a = ap.parse_args()
    cat = json.loads(CATALOG.read_text()) if CATALOG.exists() else {"packages": []}
    have = {p["key"]: p for p in cat["packages"]}
    keys = [k for k, r in SOURCES["models"].items() if a.which in (k, r["model"], "all")]

    def save(e):   # the catalog after each step, in the recipes' order
        have[e["key"]] = e
        order = list(SOURCES["models"])
        cat["packages"] = sorted(have.values(), key=lambda p: order.index(p["key"]))
        CATALOG.write_text(json.dumps(cat, indent=2) + "\n")

    for key in keys:
        r = SOURCES["models"][key]
        path = a.dir / f"{r['name']}.flashbang.zip"
        if not path.exists():
            print("missing", path)
            continue
        e = have.get(key, {})
        if e.get("size") != path.stat().st_size or not e.get("sha256"):
            print("hashing", path, flush=True)
            e = {"key": key, "file": path.name, "url": "", "size": path.stat().st_size, "sha256": sha256(path),
                 "core": core(path), "source": source(r), "release": BASE[r["model"]].split("/")[1]}
            save(e)
        if a.upload and not e["url"]:
            repo = f"{a.namespace}/{REPOS[r['model']]}"
            work = a.dir / ".publish" / r["model"]
            work.mkdir(parents=True, exist_ok=True)
            quants = [s for s in SOURCES["models"].values() if s["model"] == r["model"]]
            (work / "README.md").write_text(card(r["model"], quants, a.namespace))
            (work / "LICENSE").write_bytes(urllib.request.urlopen(quants[0]["license"]["url"]).read())
            subprocess.run([a.hf, "repos", "create", repo, "--public", "--exist-ok"], check=True)
            subprocess.run([a.hf, "upload", repo, str(work), ".", "--commit-message", f"Card and license for {r['name']}"], check=True)
            subprocess.run([a.hf, "upload", repo, str(path), path.name, "--commit-message", f"Add {path.name}"], check=True)
            rev = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}"))["sha"]
            e["url"] = f"https://huggingface.co/{repo}/resolve/{rev}/{path.name}"
            save(e)
        print(key, e["size"], e["sha256"][:12], e["url"] or "(not uploaded)", flush=True)


if __name__ == "__main__":
    main()
