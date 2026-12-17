import argparse, hashlib, json, math, os, shutil, struct, subprocess, sys, tempfile, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from export_gguf import digest_range, inspect_file, tensor_path
import abliteration, histograms

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "model_sources.json").read_text())
MODELS = Path(os.environ.get("FLASHBANG_MODEL_PATH") or Path.home() / ".cache/flashbang/models")   # as the app
CHUNK = 8 << 20
# a tensor over PART bytes goes in entries of whole rows of at most PART (archive scanners, the Hub's among them, flag
# members over 10 GB as unsafe), <entry>.0, <entry>.1 .., its manifest line naming them <entry>.0+<entry>.1+..
PART = 4 << 30


MAIN = ("text", "image")   # the groups whose manifest is the package's manifest.txt: a language model's, an image model's


def inspect(path):   # inspect_file, or the same of a safetensors file's f32 tensors
    if path.suffix != ".safetensors":
        return inspect_file(path)
    stat = path.stat()
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    tensors = [dict(name=k, file=tensor_path(k, "fp32"), extension="fp32", shape=t["shape"][::-1],
                    size_bytes=t["data_offsets"][1] - t["data_offsets"][0], source_offset=8 + n + t["data_offsets"][0])
               for k, t in header.items() if k != "__metadata__" and t["dtype"] == "F32"]
    return dict(metadata={}), tensors, (stat.st_size, stat.st_mtime_ns)


def matches(path, source):
    return (path.is_file() and path.stat().st_size == source["size"] and
            digest_range(path, 0, source["size"]) == source["sha256"])


def download(source, dest, byte_range=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if matches(dest, source):
        return dest
    print("download", source["url"], flush=True)
    partial = dest.with_name(dest.name + ".part")
    if byte_range is None and shutil.which("aria2c"):
        subprocess.run(["aria2c", "-x", "16", "-s", "16", "-c", "--auto-file-renaming=false",
                        "--allow-overwrite=true", "--summary-interval=30", "--console-log-level=warn",
                        "--checksum=sha-256=" + source["sha256"], "-d", str(dest.parent), "-o", partial.name,
                        source["url"]], check=True)   # aria2 checks the SHA-256
    else:
        headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
        with urllib.request.urlopen(urllib.request.Request(source["url"], headers=headers), timeout=120) as r:
            if byte_range and (r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                    f"bytes {byte_range[0]}-{byte_range[1]}/")):
                raise ValueError("server did not honor the MTP byte range")
            with partial.open("wb") as f:
                left = source["size"]
                while left:
                    b = r.read(min(left, CHUNK))
                    if not b:
                        raise ValueError(f"short download: {dest}")
                    f.write(b)
                    left -= len(b)
                if r.read(1):
                    raise ValueError(f"oversized download: {dest}")
        if not matches(partial, source):
            raise ValueError(f"SHA-256 mismatch: {partial}")
    partial.replace(dest)
    return dest


def find_local(source, folders):
    for folder in folders:
        for path in folder.rglob(source["name"]):
            print("check local", path, flush=True)
            if matches(path, source):
                return path
    return None


def mtp_gguf(dest, recipe):
    if matches(dest, recipe):
        return dest
    if "url" in recipe:   # a published drafter GGUF (DSF's DSpark), packed as it is
        return download(recipe, dest)
    src = dest.parent / "mtp-source"
    mtp = SOURCES["qfn_mtp"]
    for t in mtp["tensors"]:
        download(dict(url=mtp["repo"] + t["shard"], size=t["bytes"], sha256=t["sha256"]),
                 src / t["file"], (t["start"], t["end"]))
    (src / "mtp-manifest.json").write_text(json.dumps(mtp["tensors"]))
    subprocess.run([sys.executable, str(HERE / "mtp_pack.py"), "--src", str(src), "--out", str(dest)], check=True)
    if not matches(dest, recipe):
        raise ValueError("packed MTP differs from the known-good IQ4_NL GGUF")
    return dest


def dflash_gguf(dest, recipe):   # a DFlash2 drafter, converted from its pinned safetensors by tool/dflash_pack.py
    if matches(dest, recipe):
        return dest
    src = dest.parent / "dflash-source"
    s = SOURCES[recipe["source"]]
    for f in s["files"]:
        download(dict(url=s["repo"] + f["name"], size=f["size"], sha256=f["sha256"]), src / f["name"])
    opt = ["--source", s["source"]] if "source" in s else []
    if "quants" in recipe:   # the matrices of a published GGUF of it
        q = recipe["quants"]
        opt += ["--quants", str(download(q, src / q["name"]))]
    subprocess.run([sys.executable, "-I", str(HERE / "dflash_pack.py"), "--src", str(src), "--out", str(dest), "--quant", recipe.get("quant", "bf16")] + opt,
                   check=True)
    if not matches(dest, recipe):
        raise ValueError("converted drafter differs from the known-good GGUF")
    return dest


def m5n_gguf(dest, recipe):
    # Mistral 5 Nano's text (by quant), MTP or vision GGUF, converted from its pinned checkpoint by tool/m5n_pack.py with
    # ggml's quantizer (FLASHBANG_GGML: the folder with libggml-base); the checkpoint is shared by every quant
    if matches(dest, recipe):
        return dest
    s = SOURCES["m5n_checkpoint"]
    ckpt = dest.parent.parent / "m5n-checkpoint"
    for f in s["files"]:
        download(dict(url=s["repo"] + f["name"], size=f["size"], sha256=f["sha256"]), ckpt / f["name"])
    kind = recipe["convert"]
    out = ["--quant", "mxfp4", "--" + kind] if kind in ("mtp", "vision") else ["--quant", kind, "--out"]
    subprocess.run([sys.executable, "-I", str(HERE / "m5n_pack.py"), "--src", str(ckpt), "--ggml", os.environ["FLASHBANG_GGML"],
                    *out, str(dest)], check=True)
    if not matches(dest, recipe):
        raise ValueError("converted GGUF differs from the known-good one")
    return dest


def m5n_asset(dest, s):   # Mistral 5 Nano's tokenizer.json, from its checkpoint's tekken.json by tool/m5n_tok.py
    if matches(dest, s):
        return dest
    c = SOURCES["m5n_checkpoint"]
    t = next(f for f in c["files"] if f["name"] == "tekken.json")
    src = download(dict(url=c["repo"] + t["name"], size=t["size"], sha256=t["sha256"]), dest.parent / "tekken" / t["name"])
    subprocess.run([sys.executable, "-I", str(HERE / "m5n_tok.py"), str(src), str(dest)], check=True)
    if not matches(dest, s):
        raise ValueError("converted tokenizer differs from the known-good one")
    return dest


def group_gguf(path, source, group):   # a group's GGUF that is built rather than downloaded as it is
    return m5n_gguf(path, source) if "convert" in source else mtp_gguf(path, source) if group == "mtp" else dflash_gguf(path, source)


def entry(z, name, size):
    info = zipfile.ZipInfo(name)
    info.compress_type = zipfile.ZIP_STORED
    info.file_size = size
    # ZipFile adds 20 bytes for the ZIP64 local size fields. Pad tensor starts to a direct-I/O sector.
    pad = -(z.fp.tell() + 30 + len(name.encode("utf-8")) + 20 + 4) % 4096
    info.extra = struct.pack("<HH", 0xFB01, pad) + bytes(pad)
    return z.open(info, "w", force_zip64=True)


def spans(size, shape):   # a tensor's entries: (start, bytes), whole rows of at most PART bytes (one when it fits)
    row = size // math.prod(shape[1:]) if len(shape) > 1 else size
    step = max(1, PART // row) * row
    return [(a, min(step, size - a)) for a in range(0, size, step)]


def add_group(z, paths, group, hashes, prefix="", borrowed=(), hp={}):
    # prefix: before every tensor name of the group (DSF's DSpark drafter, whose names are its own blk.0 .. blk.2);
    # borrowed: shards of another set standing in for one of this set's (a source's "replaces"); hp: the recipe's own
    # (flashbang.mtp_depth: the MTP drafts a step its layer is good for)
    lines = ["root .", *(f"hp {k} {v}" for k, v in hp.items())]
    names = set()
    template = None
    for index, path in enumerate(paths):
        source, tensors, stamp = inspect(path)
        meta = source["metadata"]
        if group == "text" and path not in borrowed and meta.get("split.count", {}).get("value", 1) != len(paths):
            raise ValueError("incomplete GGUF shard set")
        if index == 0:
            template = meta.get("tokenizer.chat_template", {}).get("value")
            for k, m in meta.items():
                v = m.get("value")
                vals = v if isinstance(v, list) else [v]
                if vals and all(isinstance(x, (int, float)) for x in vals):
                    lines.append(f"hp {k} " + " ".join(str(int(x) if isinstance(x, bool) else x) for x in vals))
        print("pack", path, len(tensors), "tensors", flush=True)
        for t in tensors:
            name, tn = group + "/" + t["file"], prefix + t["name"]
            if tn in names:
                raise ValueError(f"duplicate tensor: {tn}")
            names.add(tn)
            parts = spans(t["size_bytes"], t["shape"])
            files = [name if len(parts) == 1 else f"{name}.{k}" for k in range(len(parts))]
            for f, (at, n) in zip(files, parts):
                with entry(z, f, n) as out:
                    hashes[f] = digest_range(path, t["source_offset"] + at, n, out)
            lines.append(f"t {tn} {t['extension']} {' '.join(map(str, t['shape']))} {'+'.join(files)}")
        if stamp != (path.stat().st_size, path.stat().st_mtime_ns):
            raise ValueError(f"GGUF changed while packing: {path}")
    dense = any(n.endswith(".ffn_down.weight") for n in names) and not any(n.endswith("_exps.weight") for n in names)   # (GLM's first layers: dense)
    if group == "text" and dense and not any("nextn.eh_proj.weight" in n for n in names):
        raise ValueError("dense GGUF is missing its MTP layer")
    manifest = "manifest.txt" if group in MAIN else group + ".manifest.txt"
    z.writestr(manifest, "\n".join(lines) + "\n")
    return template


def add_abliteration(z, model, hashes, folder):   # the model's edits (tool/abliteration.py), the ones that are the same bytes once
    lines, files = ["root ."], {}
    for n, b in abliteration.edits(model, folder).items():
        if len(b) > 4:
            raise ValueError(f"{n}: {len(b)} directions, the engine takes 4 (rt/ops.cu EDIT_K)")
        sha = hashlib.sha256(b.tobytes()).hexdigest()
        if sha not in files:
            files[sha] = f"abliterated/{n}.fp32"
            hashes[files[sha]] = sha
            with entry(z, files[sha], b.nbytes) as out:
                out.write(b.tobytes())
        lines.append(f"t {n} fp32 {b.shape[1]} {b.shape[0]} {files[sha]}")
    z.writestr("abliterated.manifest.txt", "\n".join(lines) + "\n")


def verify(path, required):   # the layout; the tensors' SHA-256 are of the very bytes written (digest_range)
    with zipfile.ZipFile(path) as z, path.open("rb") as raw:
        if len(z.namelist()) != len(set(z.namelist())) or any(i.compress_type != zipfile.ZIP_STORED for i in z.infolist()):
            raise ValueError("archive must have unique, uncompressed entries")
        for name in required:
            z.getinfo(name)
        hashes = json.loads(z.read("sha256sums.json"))
        for info in z.infolist():
            if info.filename in hashes:
                raw.seek(info.header_offset + 26)
                nl, xl = struct.unpack("<HH", raw.read(4))
                if (info.header_offset + 30 + nl + xl) % 4096:
                    raise ValueError(f"unaligned tensor: {info.filename}")
            else:
                z.read(info)  # ZIP CRC checks the small assets and manifests.
    print("verified", path, flush=True)


def provenance(recipe):
    p = dict(model=recipe, assets=recipe.get("assets", SOURCES["assets"]))
    if recipe["model"] == "qfn":
        p["qfn_mtp"] = SOURCES["qfn_mtp"]
    if recipe["model"] == "m5n":   # its GGUFs are converted from this checkpoint
        p["m5n_checkpoint"] = SOURCES["m5n_checkpoint"]
    if "dflash" in recipe:
        p["dflash"] = SOURCES[recipe["dflash"]["source"]]
    if recipe["model"] in SOURCES["abliterations"]:
        p["abliteration"] = SOURCES["abliterations"][recipe["model"]]
    return json.dumps(p, indent=2) + "\n"


def update_group(key, args, group):
    # an existing package's MTP, drafter or abliteration group swapped for its recipe's in place (or added before its
    # assets): the entries before it stay where they are, the ones after it (vision, assets, histograms) move up behind it
    recipe = SOURCES["models"][key]
    out = args.out / (recipe["name"] + ".flashbang.zip")
    if group != "abliterated":
        gguf = find_local(recipe[group], args.gguf_dir) or group_gguf(args.out / ".downloads" / key / recipe[group]["name"], recipe[group], group)
    with zipfile.ZipFile(out) as z:
        infos = z.infolist()
        hashes = {k: v for k, v in json.loads(z.read("sha256sums.json")).items() if not k.startswith(group + "/")}
        mine = [i.header_offset for i in infos if i.filename.startswith(group + "/")]
        cut = min(mine) if mine else min(i.header_offset for i in infos if i.filename not in hashes and not i.filename.endswith("manifest.txt"))
        keep = [i for i in infos if i.header_offset < cut]
        tail = [(i.filename, z.read(i)) for i in infos if i.header_offset >= cut and not i.filename.startswith(group)]
    old = out.with_name(out.name + ".tail")   # the bytes from the cut on, put back if this fails
    with out.open("rb") as f, old.open("wb") as b:
        f.seek(cut)
        shutil.copyfileobj(f, b, CHUNK)
    try:
        with out.open("r+b") as f:
            f.seek(cut)
            f.truncate()
            with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
                z.filelist, z.NameToInfo = keep, {i.filename: i for i in keep}
                if group == "abliterated":
                    add_abliteration(z, recipe["model"], hashes, args.out / ".downloads/abliteration")
                else:
                    add_group(z, [gguf], group, hashes, recipe[group].get("prefix", ""))
                for name, b in tail:
                    if name in hashes:   # a tensor: aligned as packed
                        with entry(z, name, len(b)) as o:
                            o.write(b)
                    else:
                        z.writestr(name, provenance(recipe) if name == "sources.json" else
                                   json.dumps(hashes, indent=2) + "\n" if name == "sha256sums.json" else b)
        verify(out, ["manifest.txt", group + ".manifest.txt", "sha256sums.json"])
    except BaseException:
        with out.open("r+b") as f, old.open("rb") as b:
            f.seek(cut)
            shutil.copyfileobj(b, f, CHUNK)
            f.truncate()
        raise
    finally:
        old.unlink(missing_ok=True)
    print(f"ready {out} ({out.stat().st_size / 1e9:.2f} GB)", flush=True)


def split_parts(key, args):
    # an existing package's tensors over PART rewritten as parts (their manifest lines, hashes and histograms renamed to
    # match), every other entry copied as it is and in order, so a Hub upload finds nearly all of its chunks again;
    # each tensor copied is checked against its SHA-256 on the way
    out = args.out / (SOURCES["models"][key]["name"] + ".flashbang.zip")
    with zipfile.ZipFile(out) as z:
        infos = z.infolist()
        hashes = json.loads(z.read("sha256sums.json"))
        mans = {i.filename: z.read(i).decode() for i in infos if i.filename.endswith("manifest.txt")}
    size = {i.filename: i.file_size for i in infos}
    split = {}   # entry -> its parts: (name, start, bytes)
    for man, text in mans.items():
        lines = []
        for line in text.splitlines():
            p = line.split()
            if p[:1] == ["t"] and "+" not in p[-1] and size[p[-1]] > PART:
                parts = spans(size[p[-1]], [int(v) for v in p[3:-1]])
                split[p[-1]] = [(f"{p[-1]}.{k}", a, n) for k, (a, n) in enumerate(parts)]
                line = " ".join(p[:-1] + ["+".join(s[0] for s in split[p[-1]])])
            lines.append(line)
        mans[man] = "\n".join(lines) + "\n"
    if not split:
        print(f"{out}: no tensor over {PART} bytes", flush=True)
        return
    temp = out.with_name(out.name + ".split.zip")
    try:
        with zipfile.ZipFile(out) as src, out.open("rb") as raw, \
                zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            done = {}   # the new hashes, in the old order
            for i in infos:
                n = i.filename
                raw.seek(i.header_offset + 26)
                start = i.header_offset + 30 + sum(struct.unpack("<HH", raw.read(4)))
                if n in hashes:   # a tensor (or its parts), aligned as packed
                    whole = hashlib.sha256()
                    for f, a, k in split.get(n, [(n, 0, i.file_size)]):
                        part = hashlib.sha256()
                        with entry(z, f, k) as o:
                            copy_range(raw, start + a, k, o, part, whole)
                        done[f] = part.hexdigest()
                    if whole.hexdigest() != hashes[n]:
                        raise ValueError(f"{n}: SHA-256 differs from sha256sums.json")
                    continue
                info = zipfile.ZipInfo(n, i.date_time)
                info.external_attr = i.external_attr
                if n in mans:
                    b = mans[n].encode()
                elif n == "sha256sums.json":   # (after every tensor)
                    new = {}
                    for k, v in hashes.items():
                        for f in [s[0] for s in split[k]] if k in split else [k]:
                            new[f] = done[f]
                    b = (json.dumps(new, indent=2) + "\n").encode()
                else:
                    b = src.read(i)
                    if n.endswith(".png") and n[:-4] in split:   # a histogram: named after its tensor's entries
                        info.filename = "+".join(s[0] for s in split[n[:-4]]) + ".png"
                z.writestr(info, b)
        verify(temp, ["manifest.txt", "sha256sums.json"])
        temp.replace(out)
    finally:
        temp.unlink(missing_ok=True)
    print(f"split {', '.join(split)} in {out} ({out.stat().st_size / 1e9:.2f} GB)", flush=True)


def copy_range(raw, start, n, out, *hashes):   # bytes start .. start + n of an open file into out, through each hash
    raw.seek(start)
    while n:
        b = raw.read(min(n, CHUNK))
        if not b:
            raise ValueError("unexpected end of the archive")
        for h in hashes:
            h.update(b)
        out.write(b)
        n -= len(b)


def build(key, args):
    recipe = SOURCES["models"][key]
    out = args.out / (recipe["name"] + ".flashbang.zip")
    if out.exists():
        raise FileExistsError(f"already exists: {out}")
    work = args.out / ".downloads" / key
    work.mkdir(parents=True, exist_ok=True)
    groups = {}
    borrowed = set()
    for group in ("text", "image", "encoder", "vae", "mtp", "dflash", "vision"):
        if group not in recipe:
            continue
        built = group in ("mtp", "dflash")
        sources = [recipe[group]] if built else recipe[group]
        groups[group] = []
        with ThreadPoolExecutor(8) as ex:   # each local GGUF's check is a whole SHA-256 read: the shards in parallel
            local = list(ex.map(lambda s: find_local(s, args.gguf_dir), sources))
        for source, path in zip(sources, local):
            if path is None:
                dest = work / source["name"]
                path = group_gguf(dest, source, group) if built or "convert" in source else download(source, dest)
            groups[group].append(path)
            if "replaces" in source:
                borrowed.add(path)
    # the front end's assets: the shared ones, or the recipe's own (one with "content" is that JSON, with "text" that text,
    # with "convert" built by m5n_asset)
    asset_list = recipe.get("assets", SOURCES["assets"])
    folder = args.out / ".downloads" / "assets" / (recipe["model"] if "assets" in recipe else "")
    assets = {s["name"]: (json.dumps(s["content"], indent=2) + "\n").encode() if "content" in s else s["text"].encode() if "text" in s else
              m5n_asset(folder / s["name"], s) if "convert" in s else download(s, folder / s["name"])
              for s in asset_list}
    assets["LICENSE"] = download(recipe["license"], args.out / ".downloads" / "assets" / recipe["model"] / "LICENSE")   # the model's
    need = sum(p.stat().st_size for ps in groups.values() for p in ps) + (128 << 20)
    if shutil.disk_usage(args.out).free < need:
        raise OSError(f"need about {need / 1e9:.1f} GB free for the archive")
    with tempfile.NamedTemporaryFile(dir=args.out, prefix=out.name + ".", suffix=".partial.zip", delete=False) as f:
        temp = Path(f.name)
    try:
        hashes = {}
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for group, paths in groups.items():
                template = add_group(z, paths, group, hashes, recipe[group].get("prefix", "") if group == "mtp" else "", borrowed,
                                     recipe.get("hp", {}) if group == "text" else {})
                if group in ("text", "encoder") and recipe.get("gguf_template"):
                    if not template:
                        raise ValueError("GGUF has no chat template")
                    z.writestr("chat_template.jinja", template)
            if recipe["model"] in SOURCES["abliterations"]:
                add_abliteration(z, recipe["model"], hashes, args.out / ".downloads/abliteration")
            for name, path in assets.items():
                if name != "chat_template.jinja" or not recipe.get("gguf_template"):
                    z.writestr(name, path if isinstance(path, bytes) else path.read_bytes())
            z.writestr("sources.json", provenance(recipe))
            z.writestr("sha256sums.json", json.dumps(hashes, indent=2) + "\n")
        histograms.add(temp)
        verify(temp, ["manifest.txt", *(g + ".manifest.txt" for g in groups if g not in MAIN), "chat_template.jinja", *assets])
        temp.rename(out)
    finally:
        temp.unlink(missing_ok=True)
    if not args.keep_gguf:
        # Only our private download directory; borrowed GGUFs are never deleted.
        for path in work.rglob("*"):
            if path.is_file() and path.resolve().is_relative_to(work.resolve()):
                path.unlink()
    print(f"ready {out} ({out.stat().st_size / 1e9:.2f} GB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Build one stored ZIP per model, including MTP, DFlash2, vision (an image model: its text encoder and VAE), an abliteration's edits and frontend assets.")
    models = sorted({r["model"] for r in SOURCES["models"].values()})
    ap.add_argument("model", choices=[*SOURCES["models"], *models, "all"], help="a recipe (<model>-<quant>, e.g. 35b-q4), a model (its quants) or all")
    ap.add_argument("--out", type=Path, default=MODELS, help=f"where the packages go (default {MODELS})")
    ap.add_argument("--gguf-dir", type=Path, action="append", default=[], help="reuse matching local GGUFs (searched recursively, never deleted)")
    ap.add_argument("--keep-gguf", action="store_true", help="keep downloaded GGUFs and MTP intermediates after successful verification")
    ap.add_argument("--update-mtp", action="store_true", help="swap an existing package's MTP group for the recipe's, in place")
    ap.add_argument("--update-dflash", action="store_true", help="add or swap an existing package's DFlash2 drafter group, in place")
    ap.add_argument("--update-abliteration", action="store_true", help="add or swap an existing package's abliteration, in place")
    ap.add_argument("--split-parts", action="store_true", help=f"rewrite an existing package's tensors over {PART >> 30} GiB as parts")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for key in [k for k, r in SOURCES["models"].items() if args.model in (k, r["model"], "all")]:
        if args.split_parts:
            split_parts(key, args)
        elif args.update_mtp or args.update_dflash or args.update_abliteration:
            update_group(key, args, "mtp" if args.update_mtp else "dflash" if args.update_dflash else "abliterated")
        else:
            build(key, args)


if __name__ == "__main__":
    main()
