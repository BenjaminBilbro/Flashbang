# A PyTorch reference of Mistral 5 Nano's forward pass (rt/m5n.h; Mistral's vLLM fork, MistralLarge5ForCausalLM)
# over a text GGUF of tool/m5n_pack.py, in f32 on one GPU: Mistral's bf16 rounding points, FP8 KV cache and FP8 indexer
# are not emulated (as llama.cpp and the engine). The weights stay quantized (the dense ones on the GPU, the routed
# experts in host memory) and are dequantized as they are used. Greedy goldens of tool/oracle.py's prompts in its format:
#   python -I tool/m5n_ref.py <text.gguf> --tok <folder with tokenizer.json, chat_template.jinja, generation_config.json>
#       --golden <out.json> [--n 48] [--long <text file>]
#   python -I tool/m5n_ref.py <text.gguf> --ids 1,1234,... [--n 8] [--dump out.npz]   the top logits of each step
import argparse, math, sys
from pathlib import Path
import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType as Q

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda")
F = torch.float32

# ---- dequantization of ggml blocks on the GPU (rows of bytes -> f32 rows)

FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=F, device=dev)


def f16(b):   # [..., 2] bytes -> f32
    return b.contiguous().view(torch.float16).to(F)[..., 0]


def deq(b, qt):   # b: uint8 [rows, row bytes] on the GPU
    rows = b.shape[0]
    if qt == Q.F32:
        return b.view(F)
    if qt == Q.F16:
        return b.view(torch.float16).to(F)
    if qt == Q.Q8_0:
        b = b.view(rows, -1, 34)
        return (f16(b[..., :2])[..., None] * b[..., 2:].view(torch.int8).to(F)).view(rows, -1)
    if qt == Q.MXFP4:
        b = b.view(rows, -1, 17)
        s = torch.ldexp(torch.ones((), dtype=F, device=dev), b[..., 0].to(torch.int32) - 127)
        c = torch.cat([b[..., 1:] & 15, b[..., 1:] >> 4], -1).long()
        return (FP4[c] * s[..., None]).view(rows, -1)
    if qt == Q.Q2_K:   # scales[16] qs[64] d dmin
        b = b.view(rows, -1, 84)
        sc, qs, d, m = b[..., :16].long(), b[..., 16:80].long(), f16(b[..., 80:82]), f16(b[..., 82:84])
        q = torch.stack([(qs.view(*qs.shape[:-1], 2, 32) >> (2 * j)) & 3 for j in range(4)], -2)   # [.., h, j, 32]
        si = sc.view(*sc.shape[:-1], 2, 4, 2)[..., torch.arange(32, device=dev) // 16]             # [.., h, j, 32]
        y = d[..., None, None, None] * (si & 15) * q - m[..., None, None, None] * (si >> 4)
        return y.reshape(rows, -1).to(F)
    if qt == Q.Q3_K:   # hmask[32] qs[64] scales[12] d
        b = b.view(rows, -1, 110)
        hm, qs, sb, d = b[..., :32].long(), b[..., 32:96].long(), b[..., 96:108].long(), f16(b[..., 108:110])
        i = torch.arange(16, device=dev)
        lo = (sb[..., i % 8] >> (4 * (i // 8))) & 15
        hi = (sb[..., 8 + i % 4] >> (2 * (i // 4))) & 3
        sc = (lo | hi << 4) - 32                                                                    # [.., 16]
        q = torch.stack([(qs.view(*qs.shape[:-1], 2, 32) >> (2 * j)) & 3 for j in range(4)], -2)   # [.., h, j, 32]
        bit = torch.stack([torch.stack([(hm >> (4 * h + j)) & 1 for j in range(4)], -2) for h in range(2)], -3)
        si = sc.view(*sc.shape[:-1], 2, 4, 2)[..., torch.arange(32, device=dev) // 16]
        y = d[..., None, None, None] * si * (q - 4 * (1 - bit))
        return y.reshape(rows, -1).to(F)
    raise SystemExit(f"no dequantization for {qt.name}")


# ---- the GGUF

ap = argparse.ArgumentParser()
ap.add_argument("gguf")
ap.add_argument("--ids")
ap.add_argument("--tok")
ap.add_argument("--golden", type=Path)
ap.add_argument("--long")
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--chunk", type=int, default=256)
ap.add_argument("--dump")
ap.add_argument("--check", action="store_true", help="compare the GPU dequantization with gguf-py's")
a = ap.parse_args()

r = GGUFReader(a.gguf)
HP = {k: f.contents() for k, f in r.fields.items() if k.startswith("mistral5n.")}
T = {t.name: t for t in r.tensors}
MIX, FFN = HP["mistral5n.block_mixers"], HP["mistral5n.block_ffns"]
NB, D = len(MIX), HP["mistral5n.embedding_length"]
EPS, TOPK, ITOP = HP["mistral5n.rms_eps"], HP["mistral5n.expert_used_count"], HP["mistral5n.indexer.top_k"]
SCALE, CLAMP = HP["mistral5n.expert_weights_scale"], HP["mistral5n.relu2_clamp"]
H, HK, HV, NH = 24, 128, 64, 3   # GDP heads, k and v head sizes, Householder steps


def rows_of(t):   # the tensor's bytes as [rows, row bytes] (a 3-D tensor: [experts * rows, ..])
    x = np.asarray(t.data)
    return x.reshape(-1, x.shape[-1]).view(np.uint8) if t.tensor_type not in (Q.F32, Q.F16) else \
        x.reshape(-1, int(t.shape[0])).view(np.uint8)


class Lin:   # y = x W^T, W kept quantized on the GPU
    def __init__(self, name):
        t = T[name]
        self.qt, self.b = t.tensor_type, torch.from_numpy(rows_of(t).copy()).to(dev)

    def w(self):
        return deq(self.b, self.qt)

    def __call__(self, x):
        return x @ self.w().T


def vec(name):
    return torch.from_numpy(np.asarray(T[name].data, dtype=np.float32).copy()).to(dev)


if a.check:
    from gguf import quants
    seen = set()
    for t in r.tensors:
        if t.tensor_type in (Q.Q8_0, Q.MXFP4, Q.Q2_K, Q.Q3_K) and t.tensor_type not in seen:
            seen.add(t.tensor_type)
            b = rows_of(t)[:64]
            ref = quants.dequantize(b, t.tensor_type).reshape(64, -1)
            got = deq(torch.from_numpy(b.copy()).to(dev), t.tensor_type).cpu().numpy()
            print(t.name, t.tensor_type.name, "max |diff|", np.abs(ref - got).max(), "max |x|", np.abs(ref).max())
    sys.exit()


class Experts:   # one MoE layer's routed experts, quantized in host memory
    def __init__(self, name):
        t = T[name]
        self.qt, self.x = t.tensor_type, np.asarray(t.data)   # [512, rows, row bytes]

    def get(self, e):
        return deq(torch.from_numpy(np.ascontiguousarray(self.x[e])).to(dev), self.qt)


class Block:
    def __init__(self, n):
        p = f"blk.{n}."
        self.mix, self.ffn = MIX[n], FFN[n]
        self.attn_norm, self.attn_read, self.attn_write, self.attn_retain = (vec(p + s) for s in
                                                                             ("attn_norm.weight", "attn_read", "attn_write", "attn_retain"))
        if self.mix == "M":
            self.qkv = [Lin(p + "gdp_q.weight"), Lin(p + "gdp_k.weight"), Lin(p + "gdp_v.weight")]
            self.gate, self.out = Lin(p + "gdp_gate.weight"), Lin(p + "attn_output.weight")
            self.beta, self.decay = vec(p + "gdp_beta.weight").view(H * NH, D), vec(p + "gdp_decay.weight").view(H, D)
            self.conv = torch.cat([vec(p + f"gdp_{c}_conv.weight").view(-1, 4) for c in "qkv"])   # [16896, 4]
            self.a_log, self.dt_bias, self.onorm = vec(p + "gdp_a_log"), vec(p + "gdp_dt_bias"), vec(p + "gdp_norm.weight")
        else:
            self.q, self.k, self.v, self.out = (Lin(p + s) for s in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"))
            self.iqn_w, self.iqn_b, self.ikn_w, self.ikn_b = (vec(p + s) for s in
                                                              ("idx_q_norm.weight", "idx_q_norm.bias", "idx_k_norm.weight", "idx_k_norm.bias"))
            self.iq, self.ik, self.iw = Lin(p + "idx_q.weight"), Lin(p + "idx_k.weight"), vec(p + "idx_w.weight").view(4, D)
        if self.ffn != ".":
            self.ffn_norm, self.ffn_read, self.ffn_write, self.ffn_retain = (vec(p + s) for s in
                                                                             ("ffn_norm.weight", "ffn_read", "ffn_write", "ffn_retain"))
        if self.ffn == "-":
            self.up, self.down = Lin(p + "ffn_up.weight"), Lin(p + "ffn_down.weight")
        if self.ffn == "E":
            self.router, self.bias = vec(p + "ffn_gate_inp.weight").view(-1, D), vec(p + "exp_probs_b.bias")
            self.ldown, self.lnorm, self.lup = Lin(p + "ffn_latent_down.weight"), vec(p + "ffn_latent_norm.weight"), Lin(p + "ffn_latent_up.weight")
            self.eup, self.edown = Experts(p + "ffn_up_exps.weight"), Experts(p + "ffn_down_exps.weight")
            self.sup, self.sdown = Lin(p + "ffn_up_shexp.weight"), Lin(p + "ffn_down_shexp.weight")
            self.short_norm, self.short_read = vec(p + "ffn_short_norm.weight"), vec(p + "ffn_short_read")


print("loading", a.gguf, flush=True)
B = [Block(n) for n in range(NB)]
EMB = T["token_embd.weight"]
OUT, OUT_NORM, OUT_READ = Lin("output.weight"), vec("output_norm.weight"), vec("output_read")


# ---- the forward pass

def rms(x, w, eps=EPS):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w


def ln(x, w, b, eps):
    m = x.mean(-1, keepdim=True)
    v = ((x - m) ** 2).mean(-1, keepdim=True)
    return (x - m) * torch.rsqrt(v + eps) * w + b


def read(S, logit, w):   # S [T, 3, D]: the streams mixed by independent sigmoid gates, RMS-normed
    return rms((torch.sigmoid(logit)[None, :, None] * S).sum(1), w)


def write(S, u, wl, rl):   # every stream: retained, plus the update times its own gate
    g = 2 * torch.sigmoid(wl)
    keep = 1 - 0.1 * torch.sigmoid(-rl)
    return S * keep[None, :, None] + u[:, None, :] * g[None, :, None]


def relu2(h):
    return torch.clamp(CLAMP * torch.tanh(h / CLAMP), min=0) ** 2


def l2(x):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


class State:   # one sequence: GDP conv tails and states, attention K, V and index keys
    def __init__(self):
        self.tail = {n: torch.zeros(3, 16896, dtype=F, device=dev) for n in range(NB) if MIX[n] == "M"}
        self.M = {n: torch.zeros(H, HV, HK, dtype=F, device=dev) for n in range(NB) if MIX[n] == "M"}
        self.K, self.V, self.I = ({n: torch.zeros(0, c, dtype=F, device=dev) for n in range(NB) if MIX[n] == "*"} for c in (256, 256, 128))
        self.pos = 0


def gdp(b, n, x, st):
    Tn = x.shape[0]
    qkv = torch.cat([l(x) for l in b.qkv], -1)                                   # [T, 16896]
    xin = torch.cat([st.tail[n], qkv])
    st.tail[n] = xin[-3:].clone()
    c = sum(b.conv[:, i] * xin[i:i + Tn] for i in range(4))
    c = c * torch.sigmoid(c)
    q, k, v = c[:, :3072].view(Tn, H, HK), c[:, 3072:12288].view(Tn, H, NH, HK), c[:, 12288:].view(Tn, H, NH, HV)
    g = -torch.exp(b.a_log) * torch.nn.functional.softplus(x @ b.decay.T + b.dt_bias)   # [T, 24]
    beta = torch.sigmoid(x @ b.beta.T).view(Tn, H, NH)
    k, q = l2(k), l2(q) * HK ** -0.5
    M, o = st.M[n], torch.empty(Tn, H, HV, dtype=F, device=dev)
    for t in range(Tn):
        for j in range(NH):
            if j == 0:
                M = M * torch.exp(g[t])[:, None, None]
            kj = k[t, :, j]                                                        # [24, 128]
            d = beta[t, :, j, None] * (v[t, :, j] - torch.einsum("hvk,hk->hv", M, kj))
            M = M + d[:, :, None] * kj[:, None, :]
        o[t] = torch.einsum("hvk,hk->hv", M, q[t])
    st.M[n] = M
    z = b.gate(x).view(Tn, H, HV)
    y = o * z * torch.sigmoid(z)                                                   # o * silu(z), RMS-normed per head
    y = y * torch.rsqrt((y * y).mean(-1, keepdim=True) + EPS)
    return b.out(y.reshape(Tn, H * HV) * b.onorm)


def attention(b, n, x, st):
    Tn, p0 = x.shape[0], st.pos
    q = b.q(x).view(Tn, 16, 256)
    st.K[n] = torch.cat([st.K[n], b.k(x)])
    st.V[n] = torch.cat([st.V[n], b.v(x)])
    st.I[n] = torch.cat([st.I[n], ln(b.ik(x), b.ikn_w, b.ikn_b, 1e-6)])
    S = st.K[n].shape[0]
    pos = torch.arange(p0, p0 + Tn, device=dev)[:, None]
    vis = torch.arange(S, device=dev)[None, :] <= pos                              # [T, S] causal
    if S > ITOP:   # the indexer: each query keeps its best ITOP visible positions
        qi = b.iq(ln(x, b.iqn_w, b.iqn_b, 1e-6)).view(Tn, 4, 128)
        wi = x @ b.iw.T / math.sqrt(512)
        sc = (wi[:, :, None] * torch.relu(torch.einsum("thd,sd->ths", qi, st.I[n]))).sum(1)
        sc = sc.masked_fill(~vis, -math.inf)
        keep = torch.zeros_like(vis)
        keep.scatter_(1, sc.topk(min(ITOP, S), -1).indices, True)
        vis = vis & keep
    s = torch.einsum("thd,sd->ths", q, st.K[n]) / 16
    s = s.masked_fill(~vis[:, None, :], -math.inf)
    o = torch.einsum("ths,sd->thd", torch.softmax(s, -1), st.V[n])
    return b.out(o.reshape(Tn, 4096))


def moe(b, xs, xf):
    p = torch.sigmoid(xs @ b.router.T)                                             # [T, 512]
    sel = (p + b.bias).topk(TOPK, -1).indices
    w = p.gather(1, sel)
    w = w / w.sum(-1, keepdim=True) * SCALE
    zl = b.ldown(xs)
    r = torch.zeros_like(zl)
    for e in sel.unique().tolist():
        t, k = (sel == e).nonzero(as_tuple=True)
        h = relu2(zl[t] @ b.eup.get(e).T) @ b.edown.get(e).T
        r.index_add_(0, t, h * w[t, k, None])
    r = b.lup(rms(r, b.lnorm))
    return r + b.sdown(relu2(b.sup(xf)))


def forward(ids, st, dump=None):   # the logits of the last position
    ids = torch.tensor(ids)
    x = deq(torch.from_numpy(rows_of(EMB)[ids.numpy()].copy()).to(dev), EMB.tensor_type)
    S = x[:, None, :].repeat(1, 3, 1)
    for n, b in enumerate(B):
        S0 = S
        x = read(S0, b.attn_read, b.attn_norm)
        o = gdp(b, n, x, st) if b.mix == "M" else attention(b, n, x, st)
        S = write(S0, o, b.attn_write, b.attn_retain)
        if b.ffn != ".":
            xf = read(S, b.ffn_read, b.ffn_norm)
            u = b.down(relu2(b.up(xf))) if b.ffn == "-" else moe(b, read(S0, b.short_read, b.short_norm), xf)
            S = write(S, u, b.ffn_write, b.ffn_retain)
        if dump is not None:
            dump[f"blk{n}"] = S[-1].cpu().numpy()
    st.pos += len(ids)
    h = read(S[-1:], OUT_READ, OUT_NORM)
    return OUT(h)[0]


def run(ids, n_new, dump=None):   # chunked prefill, then greedy steps
    st, lg = State(), None
    for c in range(0, len(ids), a.chunk):
        lg = forward(ids[c:c + a.chunk], st, dump if c + a.chunk >= len(ids) else None)
    gen, tops = [], []
    for _ in range(n_new):
        top = lg.topk(5)
        tops.append([(int(i), round(float(v), 3)) for v, i in zip(top.values, top.indices)])
        gen.append(int(top.indices[0]))
        lg = forward([gen[-1]], st)
    return gen, tops


with torch.no_grad():
    if a.ids:
        dump = {} if a.dump else None
        gen, tops = run([int(i) for i in a.ids.split(",")], a.n, dump)
        for g, t in zip(gen, tops):
            print(g, t)
        if a.dump:
            np.savez(a.dump, **dump)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from tok import Tok
        from oracle import PROMPTS, long_prompts, write as write_golden
        tok = Tok(a.tok)
        prompts = long_prompts(tok, a.long) if a.long else PROMPTS
        res = []
        for kind, prompt, kw in prompts:
            ids = tok.chat(prompt, **kw) if kind == "chat" else [1] + tok.encode(prompt)   # (raw text after <s>)
            gen, _ = run(ids, a.n)
            print(repr(tok.decode(ids)[-60:]), "->", repr(tok.decode(gen)), flush=True)
            res.append({"kind": kind, "prompt": prompt, "kw": kw, "ids": ids, "gen": gen})
        write_golden(a.golden, res)
