# A PyTorch reference of Mistral 5 Nano's vision encoder (rt/m5n_vision.h; Mistral's vLLM fork, pixtral.py's
# VisionTransformer, PatchMerger and VisionLanguageAdapter) over a vision GGUF of tool/m5n_pack.py, in f32 on one GPU
# (vLLM computes in bf16: see --round). It reads an image as --mode vision does (int32 width, int32 height, then
# height x width x 3 RGB bytes, sides multiples of 28, already resized) and writes the block the engine emits as f32 to
# <image>.ref.f32: (wt + 1) x ht rows of 3072, each row of merged tokens followed by mm.img_break (mm.img_end after the
# last); then compares the engine's <image>.f32 with it, if there is one. --round f16 rounds the activations where the
# engine holds them in f16, --round bf16 where vLLM holds them in bf16 (and its residual): their rows go to
# <image>.ref-<f16|bf16>.f32 and are compared with <image>.ref.f32 (the noise of either, for scale).
#   python -I tool/m5n_vis_ref.py <vision.gguf> <image> [--stats] [--round f16|bf16]   the reference (--stats: activations' largest values)
#   python -I tool/m5n_vis_ref.py --cmp <image> [--got <suffix>]      <image>.f32 (or <image><suffix>) against <image>.ref.f32
#   python -I tool/m5n_vis_ref.py --make <picture> <image> --size WxH an input: the picture cropped to W:H, resized (bicubic)
import argparse, math, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--cmp", action="store_true")
ap.add_argument("--make", action="store_true")
ap.add_argument("--size")
ap.add_argument("--stats", action="store_true")
ap.add_argument("--round", choices=["f16", "bf16"])
ap.add_argument("--got", default=".f32")
ap.add_argument("--dev", default="cuda")
a = ap.parse_args()


def read_image(p):
    b = Path(p).read_bytes()
    w, h = np.frombuffer(b[:8], np.int32)
    return np.frombuffer(b[8:8 + w * h * 3], np.uint8).reshape(h, w, 3)


def compare(img, got=".f32"):
    got, ref = Path(img + got), Path(img + ".ref.f32")
    if not got.exists():
        print(f"no {got}: run rt\\flashbang.exe --mode vision --image {img}")
        return
    h, w, _ = read_image(img).shape
    wt, ht = w // 28, h // 28
    g, r = np.fromfile(got, np.float32), np.fromfile(ref, np.float32)
    if g.size != r.size or r.size % ((wt + 1) * ht):
        sys.exit(f"{got}: {g.size} floats, the reference {r.size} ({(wt + 1) * ht} rows)")
    g, r = g.reshape((wt + 1) * ht, -1).astype(np.float64), r.reshape((wt + 1) * ht, -1).astype(np.float64)
    tok = np.ones(len(r), bool)
    tok[wt::wt + 1] = False   # the break and end rows
    for name, m in (("image rows", tok), ("break / end rows", ~tok)):
        d, x, y = g[m] - r[m], r[m], g[m]
        cos = (x * y).sum(1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-30)
        print(f"{name}: {m.sum()} x {r.shape[1]}, max |diff| {np.abs(d).max():.4g} (max |ref| {np.abs(x).max():.4g}), "
              f"relative (norm) {np.linalg.norm(d) / np.linalg.norm(x):.4g}, cosine min {cos.min():.6f} mean {cos.mean():.6f}")
    if not tok.all():
        rows = np.flatnonzero(tok)
        cos = (g[tok] * r[tok]).sum(1) / (np.linalg.norm(g[tok], axis=1) * np.linalg.norm(r[tok], axis=1))
        worst = np.argsort(cos)[:3]
        print("worst image rows (block row: cosine):", ", ".join(f"{rows[i]}: {cos[i]:.6f}" for i in worst))


if a.make:   # a test input from a picture
    from PIL import Image
    src, out = a.files
    W, H = (int(v) for v in a.size.split("x"))
    assert W % 28 == 0 and H % 28 == 0 and max(W, H) <= 1540
    im = Image.open(src).convert("RGB")
    s = min(im.width / W, im.height / H)   # the largest W:H crop in the middle
    cw, ch = W * s, H * s
    box = ((im.width - cw) / 2, (im.height - ch) / 2, (im.width + cw) / 2, (im.height + ch) / 2)
    px = np.asarray(im.resize((W, H), Image.BICUBIC, box=box), np.uint8)
    Path(out).write_bytes(np.array([W, H], np.int32).tobytes() + px.tobytes())
    print(f"{out}: {W} x {H}, {W // 28} x {H // 28} tokens, {(W // 28 + 1) * (H // 28)} rows")
    sys.exit()

if a.cmp:
    for img in a.files:
        compare(img, a.got)
    sys.exit()

import torch
from gguf import GGUFReader

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device(a.dev)
F = torch.float32
path, img = a.files
r = GGUFReader(path)
HP = {k: f.contents() for k, f in r.fields.items() if k.startswith("clip.vision.")}
T = {t.name: t for t in r.tensors}
NL, D, FF, NH = (HP["clip.vision." + k] for k in ("block_count", "embedding_length", "feed_forward_length", "head_count"))
PS, MS, THETA, NOUT = (HP["clip.vision." + k] for k in ("patch_size", "spatial_merge_size", "rope_theta", "projection_dim"))
HD, EPS = D // NH, 1e-5
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=F, device=dev)
SD = torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=F, device=dev)


def ten(name, *shape):   # f16 stays f16 on the GPU until used
    x = torch.from_numpy(np.asarray(T[name].data).copy()).to(dev)
    return x.reshape(*shape) if shape else x


RD = {"f16": torch.float16, "bf16": torch.bfloat16}.get(a.round)


def rd(x, s=1.):   # an activation as the engine (f16) or vLLM (bf16) holds it; s: held divided by s
    return x if RD is None else (x / s).to(RD).to(F) * s


def rr(x):   # one only vLLM holds in bf16 (the residual stream, the output)
    return rd(x) if a.round == "bf16" else x


def lin(x, w):
    return x @ w.to(F).T


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


stats = {}


def note(k, x):
    stats[k] = max(stats.get(k, 0.), x.abs().max().item())


px = read_image(img)
H, W, _ = px.shape
assert H % (PS * MS) == 0 and W % (PS * MS) == 0
ph, pw = H // PS, W // PS
x = torch.from_numpy(px.copy()).to(dev).to(F)
x = (x / 255.0 - MEAN) / SD   # A3 5: x / 255, minus the mean, over the sd
x = x.permute(2, 0, 1).reshape(3, ph, PS, pw, PS).permute(1, 3, 0, 2, 4).reshape(ph * pw, 3 * PS * PS)   # row-major, [c][y][x]
h = rr(lin(rd(x), ten("v.patch_embd.weight", D, 3 * PS * PS)))
h = rr(rms(h, ten("v.pre_ln.weight")))

# 2-D rotary embedding (vLLM's precompute_freqs_cis_2d): pair p < 32 by the patch's row and freqs[2p], then by its column
# and freqs[2 (p - 32) + 1]; pairs (2p, 2p + 1) of each head
freqs = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))
rows, cols = torch.meshgrid(torch.arange(ph, device=dev), torch.arange(pw, device=dev), indexing="ij")
ang = torch.cat([torch.outer(rows.reshape(-1), freqs[::2]).float(), torch.outer(cols.reshape(-1), freqs[1::2]).float()], -1)
cos, sin = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]   # [N, 1, 64]


def rope(t):   # [N, NH, HD]
    t = t.view(*t.shape[:-1], HD // 2, 2)
    a0, a1 = t[..., 0], t[..., 1]
    return torch.stack([a0 * cos - a1 * sin, a0 * sin + a1 * cos], -1).flatten(-2)


N = ph * pw
for l in range(NL):
    p = f"v.blk.{l}."
    y = rd(rms(h, ten(p + "ln1.weight")))
    q, k, v = (rd(lin(y, ten(p + f"attn_{t}.weight"))).view(N, NH, HD) for t in "qkv")
    q, k = rd(rope(q)), rd(rope(k))
    note("q, k", torch.stack([q.abs().max(), k.abs().max()]))
    note("v", v)
    o = torch.empty(N, NH, HD, dtype=F, device=dev)
    for i in range(NH):   # full attention over the image's patches
        s = (q[:, i] @ k[:, i].T) / math.sqrt(HD)
        o[:, i] = torch.softmax(s, -1) @ v[:, i]
    note("attention out", o)
    h = rr(h + rr(lin(rd(o.reshape(N, D)), ten(p + "attn_out.weight"))))
    y = rd(rms(h, ten(p + "ln2.weight")))
    g, u = rd(lin(y, ten(p + "ffn_gate.weight"))), rd(lin(y, ten(p + "ffn_up.weight")))
    note("gate, up", torch.stack([g.abs().max(), u.abs().max()]))
    m = torch.nn.functional.silu(g) * u
    note("swiglu", m)
    h = rr(h + rr(lin(rd(m, 64. if a.round == "f16" else 1.), ten(p + "ffn_down.weight"))))   # the engine's FS
    note("residual", h)

y = rd(rms(h, ten("v.mm_norm.weight")))
ht, wt = ph // MS, pw // MS
idx = torch.arange(N, device=dev).view(ht, MS, wt, MS).permute(0, 2, 1, 3).reshape(-1, MS * MS)   # vLLM's _make_merge_indices
z = y[idx].transpose(1, 2).reshape(ht * wt, -1)   # channel-major: column c * 4 + ki * 2 + kj
z = rd(lin(z, ten("mm.merge.weight")))
note("merged", z)
z = rr(lin(z, ten("mm.1.weight")))
note("adapter hidden", z)
e = rr(lin(rd(torch.nn.functional.gelu(z, approximate="tanh")), ten("mm.2.weight")))   # projector_gelu_tanh_approximate

nb = T.get("mm.img_break")
brk = torch.from_numpy(np.asarray(nb.data, np.float32).copy()).to(dev) if nb else torch.zeros(NOUT, device=dev)
end = torch.from_numpy(np.asarray(T["mm.img_end"].data, np.float32).copy()).to(dev) if nb else torch.zeros(NOUT, device=dev)
if not nb:
    print("no mm.img_break / mm.img_end in the GGUF: zero rows in their place")
blk = []
for i in range(ht):
    blk += [e[i * wt:(i + 1) * wt], (brk if i + 1 < ht else end)[None]]
out = torch.cat(blk).cpu().numpy()
sfx = f".ref-{a.round}.f32" if a.round else ".ref.f32"
out.tofile(img + sfx)
print(f"{img}: {W} x {H}, {wt} x {ht} tokens, {out.shape[0]} rows of {out.shape[1]} to {img}{sfx}")
if a.stats:
    print("largest |values| over the layers (f16 holds 65504):", ", ".join(f"{k} {v:.4g}" for k, v in stats.items()))
compare(img, sfx if a.round else ".f32")
