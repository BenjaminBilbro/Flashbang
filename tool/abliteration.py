# The abliteration a package carries: as edits of what its model's matrices write to the residual stream, which the engine
# applies as it runs while abliterated is on (rt/ops.h op_edit). An abliteration takes directions out of such a matrix,
# W' = W - B B^T W (a direction's length is the square root of its strength), so its output becomes y - B (B^T y), whatever
# W's type, and the sum of a layer's experts needs one edit: the same few MB for every quant of a model. The sources
# (model_sources.json "abliterations") name the published ones at pinned revisions; each is read from what its author
# published: a LoRA of the directions, the edited matrices beside the stock ones, or the directions themselves.
# tool/model_zip.py packs them.
import hashlib, json, re, struct, urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCES = json.loads((Path(__file__).resolve().parent / "model_sources.json").read_text())["abliterations"]
TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 30: "BF16"}   # the GGUF types read here
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34)}


def get(url, method="GET"):
    with urllib.request.urlopen(urllib.request.Request(url, method=method, headers={"User-Agent": "flashbang"}), timeout=120) as r:
        return r.read() if method == "GET" else r.headers


def ranged(url, start, n):   # bytes start .. start + n of a URL
    for tries in range(8):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + n - 1}", "User-Agent": "flashbang"})
            with urllib.request.urlopen(req, timeout=120) as r:
                b = r.read()
            if len(b) == n:
                return b
        except OSError as error:
            if tries == 7 or getattr(error, "code", 0) in (401, 403, 404):
                raise
    raise ValueError(f"{url}: short range {start}+{n}")


def gguf(url):   # a GGUF's tensors from its header: name -> (url, type, shape, offset)
    size = int(get(url, "HEAD")["Content-Length"])
    buf, o = bytearray(), 0
    def rd(fmt):
        nonlocal o
        while len(buf) < o + struct.calcsize(fmt):
            buf.extend(ranged(url, len(buf), min(max(o + struct.calcsize(fmt) - len(buf), 8 << 20), size - len(buf))))
        v = struct.unpack_from("<" + fmt, buf, o)
        o += struct.calcsize(fmt)
        return v[0] if len(v) == 1 else v
    def rstr():
        return rd(f"{rd('Q')}s").decode()
    def value(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("I"), rd("Q")
            return [value(et) for _ in range(n)]
        return rd({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])
    magic, _, nt, nkv = rd("4s"), rd("I"), rd("Q"), rd("Q")
    if magic != b"GGUF":
        raise ValueError(f"{url}: not a GGUF")
    meta = {}
    for _ in range(nkv):
        k = rstr()
        meta[k] = value(rd("I"))
    ts = {}
    for _ in range(nt):
        name = rstr()
        shape = [rd("Q") for _ in range(rd("I"))]
        ts[name] = (url, TYPES.get(t := rd("I"), t), shape[::-1], rd("Q"))
    align = meta.get("general.alignment", 32)
    data = (o + align - 1) // align * align
    return {k: (u, ty, sh, data + off) for k, (u, ty, sh, off) in ts.items()}


def safetensors(url):   # the same of a safetensors file
    n = struct.unpack("<Q", ranged(url, 0, 8))[0]
    return {k: (url, v["dtype"], v["shape"], 8 + n + v["data_offsets"][0]) for k, v in json.loads(ranged(url, 8, n)).items() if k != "__metadata__"}


def tensors(urls):
    with ThreadPoolExecutor(8) as ex:
        return {k: v for h in ex.map(lambda u: gguf(u) if u.endswith(".gguf") else safetensors(u), urls) for k, v in h.items()}


def read(t):   # a tensor as float32, a matrix's outputs its rows
    url, ty, shape, off = t
    be, bb = BLOCK[ty]
    b = ranged(url, off, int(np.prod(shape)) // be * bb)
    if ty == "Q8_0":
        q = np.frombuffer(b, np.dtype([("d", "<f2"), ("q", "i1", 32)]))
        x = q["d"].astype("f4")[:, None] * q["q"]
    elif ty == "BF16":
        x = (np.frombuffer(b, "<u2").astype("u4") << 16).view("f4")
    else:
        x = np.frombuffer(b, "<f2" if ty == "F16" else "<f4").astype("f4")
    return x.reshape(shape)


def fit(U, A, W):   # a published change U A of W as -B B^T W: B, and how much of the change that misses
    T = U.T @ W
    M = -A @ np.linalg.pinv(T)
    B = U @ np.linalg.cholesky((M + M.T) / 2)
    D = U @ A
    return B, np.linalg.norm(D + B @ (B.T @ W)) / np.linalg.norm(D)


def direction(W, D):   # a change D = -s u u^T W, rounded: u and s
    u = np.random.default_rng(0).standard_normal(len(D)).astype("f4")
    for _ in range(8):
        u = D @ (D.T @ u)
        u /= np.linalg.norm(u)
    a = u @ W
    return u, -(u @ D) @ a / (a @ a)


# Each model's edits: blk.<l>.<what>.edit or embd.edit -> B, from the recipe's "from" (stock: the unedited matrices)

def common(src, names):   # the one direction in all of an edited model's matrices, from the change of each, and its mean strength
    stock, new = tensors(src["stock"]), tensors(src["edited"])
    def one(n):
        W = read(stock[n])
        return direction(W, read(new[n]) - W)
    with ThreadPoolExecutor(8) as ex:
        us, s = map(np.array, zip(*ex.map(one, names)))
    u = np.linalg.svd(us, full_matrices=False)[2][0]
    print(f"  strength {s.mean():.4f} ({s.min():.3f} - {s.max():.3f}), cosines to the common direction from {np.abs(us @ u).min():.5f}")
    return u[:, None], s.mean()


def qfn(src):   # one direction, out of every writer whole
    u, s = common(src, [f"blk.{l}.ffn_down_shexp.weight" for l in range(48)])
    return {f"blk.{l}.{w}.edit": u * np.sqrt(round(s, 2)) for l in range(48) for w in ("attn", "ffn")}


def q35b(src):   # a LoRA of every writer of layers 8 - 33, each with its own two directions (an expert's: its layer's)
    stock, lora = tensors(src["stock"]), tensors(src["lora"])
    def one(a):
        l, w, n = a
        B, off = fit(read(lora[n + ".lora_b"]), read(lora[n + ".lora_a"]), read(stock[n]))
        return f"blk.{l}.{w}.edit", B, off
    layers = sorted({int(n.split(".")[1]) for n in lora})
    jobs = [(l, w, f"blk.{l}.{t}.weight") for l in layers for w, t in (("attn", "attn_output" if l % 4 == 3 else "ssm_out"), ("ffn", "ffn_down_shexp"))]
    with ThreadPoolExecutor(8) as ex:
        es = list(ex.map(one, jobs))
    print(f"  off by at most {max(e[2] for e in es):.1e} of the change")
    return {n: B for n, B, _ in es}


def q27b(src):   # one direction, out of every writer whole, the MTP layer's and the token embedding among them
    u, s = common(src, [f"blk.{l}.ffn_down.weight" for l in range(65)])
    return {n: u * np.sqrt(round(s, 2)) for n in ["embd.edit"] + [f"blk.{l}.{w}.edit" for l in range(65) for w in ("attn", "ffn")]}


def q9b(src):   # a direction and a strength of its own out of each of layers 2 - 31's mixers and layers 8 - 31's FFNs
    stock, new = tensors(src["stock"]), tensors(src["edited"])
    def one(a):
        l, w, t = a
        n = f"model.language_model.layers.{l}.{t}.weight"
        W = read(stock[n])
        u, s = direction(W, read(new[n]) - W)
        return f"blk.{l}.{w}.edit", u[:, None] * np.sqrt(s)
    jobs = [(l, "attn", "self_attn.o_proj" if l % 4 == 3 else "linear_attn.out_proj") for l in range(2, 32)] + [(l, "ffn", "mlp.down_proj") for l in range(8, 32)]
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, jobs))


def glm(src):   # one direction, out of the attention and the shared expert of layers 15 - 36
    u, s = common(src, [f"blk.{l}.{t}.weight" for l in range(15, 37) for t in ("attn_output", "ffn_down_shexp")])
    return {f"blk.{l}.{w}.edit": u * np.sqrt(round(s, 2)) for l in range(15, 37) for w in ("attn", "shexp")}


def ink(src):   # a LoRA of the attention outputs of layers 4 - 23, its B the directions, each as long as its strength
    lora = tensors(src["lora"])
    bs = {int(re.search(r"layers\.(\d+)", n)[1]): read(t) for n, t in lora.items() if "lora_B" in n}
    return {f"blk.{l}.attn.edit": B / np.sqrt(np.linalg.norm(B, axis=0)) for l, B in sorted(bs.items())}


def dsf(src):   # a LoRA with one direction, meant for twice its strength: of its matrices the attention's, the shared expert's and the Engram value's
    lora = tensors(src["lora"])
    es = {}
    for n, t in sorted(lora.items()):
        l, what = n.split(".")[1], next((w for k, w in (("attn_output_b", "attn"), ("ffn_down_shexp", "shexp"), ("engram", "engram")) if k in n), None)
        if what and n.endswith("lora_b"):
            es[f"blk.{l}.{what}.edit"] = read(t)[-5120:] * np.sqrt(2)   # (the Engram matrix's outputs: keys, untouched, then the value)
    return es


def m5n(src):   # a rank-2 basis B and its strength s per block 8 - 35, as published, out of the mixer's output and the FFN's
    ffns = "--.EEE.EEEE.EEEE.EEEE.EEEE.EEEE.EEE.EE--"   # (model/mistral-5-nano.h FFNS: . none)
    ts = safetensors(src["edit"])
    out = {}
    for n in ts:
        if n.startswith("B."):
            l = int(n[2:])
            B = read(ts[n]) * np.sqrt(read(ts[f"s.{l}"]))
            out[f"blk.{l}.attn.edit"] = B
            if ffns[l] != ".":
                out[f"blk.{l}.ffn.edit"] = B
    return out


READERS = {"qfn": qfn, "35b": q35b, "27b": q27b, "9b": q9b, "glm": glm, "ink": ink, "dsf": dsf, "m5n": m5n}


def edits(model, folder):   # the model's edits: tensor -> its directions, [k][D] fp32; read once, then from folder
    src = SOURCES[model]
    f = Path(folder) / f"{model}-{hashlib.sha256(json.dumps(src).encode()).hexdigest()[:12]}.npz"
    if not f.exists():
        print("read", src["source"], flush=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **{n: np.ascontiguousarray(B.T, "<f4") for n, B in READERS[model](src["from"]).items()})
    with np.load(f) as z:
        return {n: z[n] for n in z.files}
