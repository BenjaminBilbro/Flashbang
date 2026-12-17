# Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview: Mistral's consolidated safetensors, params.json) as
# GGUFs for a package, arch "mistral5n": the text model (--out), its MTP layer (--mtp, under "mtp.") and the vision
# encoder (--vision). No GGUF of it exists that llama.cpp reads, so packages are built from Mistral's checkpoint.
# Routed experts (MXFP4 in the checkpoint): --quant mxfp4 repacks them as they are (OCP nibble pairs to ggml's halves),
# q3_K / q2_K requantize them through ggml (--ggml: the folder with libggml-base, no importance matrix); the MTP layer's
# stay MXFP4. Other matrices Q8_0: those with a qscale_weight (MXFP8 in Mistral's serving: attention, indexer q, dense
# FFNs, shared experts, mtp_linear) first rounded to E4M3 times their block scale, as vLLM loads them; the router, beta
# and decay projections, the indexer's head weights, norms, convolutions and the residual mixes F32; vision F16.
# The 72 sublayers of params.json's layer pattern become 40 blocks blk.<b> (a mixer and the FFN after it, if any;
# mistral5n.block_mixers / block_ffns): a MoE's tensors are under its mixer's index in the checkpoint, a dense FFN's under
# its own.
#   python -I tool/m5n_pack.py --src <checkpoint folder> --ggml <folder> --quant q2_K --out <text.gguf>
#       [--mtp <mtp.gguf>] [--vision <vision.gguf>]
import argparse, ctypes, json, os, struct, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from gguf import GGUFWriter, GGMLQuantizationType as Q, GGML_QUANT_SIZES

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--ggml", required=True)
ap.add_argument("--quant", choices=["mxfp4", "q3_K", "q2_K"], required=True)
ap.add_argument("--out")
ap.add_argument("--mtp")
ap.add_argument("--vision")
ap.add_argument("--threads", type=int, default=os.cpu_count())
a = ap.parse_args()
src = Path(a.src)
P = json.loads((src / "params.json").read_text())
WMAP = json.loads((src / "consolidated.safetensors.index.json").read_text())["weight_map"]
PAT = P["hybrid_layer_pattern"]
NL, D = len(PAT), P["dim"]
assert NL == P["n_layers"] and D == 3072 and P["moe"]["num_experts"] == 512

lib = None
for n in ("libggml-base.so", "ggml-base.dll", "libggml-base.dylib"):
    if (Path(a.ggml) / n).exists():
        lib = ctypes.CDLL(str(Path(a.ggml) / n))
lib.ggml_quantize_chunk.restype = ctypes.c_size_t
lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                    ctypes.c_int64, ctypes.c_void_p]
pool = ThreadPoolExecutor(a.threads)

heads = {}


def raw(name):   # a checkpoint tensor as stored, memory-mapped
    f = WMAP[name]
    if f not in heads:
        with open(src / f, "rb") as fp:
            n = struct.unpack("<Q", fp.read(8))[0]
            heads[f] = (n, json.loads(fp.read(n)))
    n, h = heads[f]
    t = h[name]
    dt = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8}[t["dtype"]]
    return np.memmap(src / f, dtype=dt, mode="r", offset=8 + n + t["data_offsets"][0], shape=tuple(t["shape"])), t["dtype"]


def f32(name):
    x, dt = raw(name)
    return (np.asarray(x, dtype=np.uint32) << 16).view(np.float32) if dt == "BF16" else np.asarray(x, dtype=np.float32)


def e4m3(x):   # round to the nearest E4M3 (ties to even), saturating at 448
    x = np.clip(x, -448, 448)
    e = np.frexp(np.abs(x))[1]
    q = np.ldexp(np.float32(1), np.maximum(e - 4, -9)).astype(np.float32)   # 3 mantissa bits; subnormals 2^-9
    return np.round(x / q) * q


def weight(name):   # a matrix as served: MXFP8 ones through their E4M3 rounding
    w = f32(name)
    sn = name[:-len("weight")] + "qscale_weight"
    if sn not in WMAP:
        return w
    s = np.repeat(f32(sn), 32, axis=1)
    return e4m3(w / s) * s


def quant(x, qt, split=True):   # f32 [rows][k] -> ggml blocks, rows split over the threads
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, x.shape[-1])
    bs, ts = GGML_QUANT_SIZES[qt]
    rows, k = x.shape
    out = np.empty((rows, k // bs * ts), np.uint8)
    step = max(1, -(-rows // (a.threads * 4))) if split else rows

    def run(r):
        n = min(step, rows - r)
        lib.ggml_quantize_chunk(int(qt), x[r:].ctypes.data, out[r:].ctypes.data, 0, n, k, None)
    if split:
        list(pool.map(run, range(0, rows, step)))
    else:
        run(0)
    return out


FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def mx_nibbles(w):   # [rows][k/2] OCP pairs (element 2i low, 2i+1 high) -> codes [rows][k/32][32]
    c = np.empty(w.shape[:-1] + (w.shape[-1] * 2,), np.uint8)
    c[..., 0::2] = w & 15
    c[..., 1::2] = w >> 4
    return c.reshape(w.shape[:-1] + (-1, 32))


def mx_ggml(w, s):   # MXFP4 as ggml's blocks: the E8M0 byte, then element j | element j + 16 << 4
    c = mx_nibbles(w)
    b = np.empty(c.shape[:-1] + (17,), np.uint8)
    b[..., 0] = s
    b[..., 1:] = c[..., :16] | (c[..., 16:] << 4)
    return b.reshape(w.shape[0], -1)


def mx_f32(w, s):
    c = mx_nibbles(w)
    sc = np.ldexp(np.float32(1), s.astype(np.int32) - 127).astype(np.float32)
    return (FP4[c] * sc[..., None]).reshape(w.shape[0], -1)


class Out:   # a GGUF written as a stream: every tensor's info first, then the data in the same order
    def __init__(self, path, kv):
        self.path, self.kv, self.ts = path, kv, []

    def add(self, name, shape, qt, make):   # shape: rows first (numpy order); make() -> the tensor's bytes or f32/f16
        self.ts.append((name, tuple(shape), qt, make))

    def write(self):
        w = GGUFWriter(self.path, "mistral5n")
        for k, v in self.kv.items():
            (w.add_uint32 if isinstance(v, int) else w.add_float32 if isinstance(v, float) else
             w.add_string if isinstance(v, str) else w.add_array)(k, v)
        for name, shape, qt, _ in self.ts:
            bs, tsz = GGML_QUANT_SIZES[qt]
            nb = int(np.prod(shape)) // bs * tsz
            if qt in (Q.F32, Q.F16):
                w.add_tensor_info(name, shape, np.float32 if qt == Q.F32 else np.float16, nb, raw_dtype=qt)
            else:
                w.add_tensor_info(name, shape[:-1] + (shape[-1] // bs * tsz,), np.uint8, nb, raw_dtype=qt)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        for i, (name, shape, qt, make) in enumerate(self.ts):
            t = make()
            bs, tsz = GGML_QUANT_SIZES[qt]
            assert t.nbytes == int(np.prod(shape)) // bs * tsz, (name, t.shape, t.dtype, shape, qt)
            w.write_tensor_data(t)
            print(f"[{i + 1}/{len(self.ts)}] {name} {qt.name} {shape}", flush=True)
        w.close()


def mat(o, name, ck, qt=Q.Q8_0):   # a checkpoint matrix
    shape = raw(ck)[0].shape
    if qt == Q.F32:
        o.add(name, shape, qt, lambda: np.ascontiguousarray(weight(ck)))
    elif qt == Q.F16:
        o.add(name, shape, qt, lambda: f32(ck).astype(np.float16))
    else:
        o.add(name, shape, qt, lambda: quant(weight(ck), qt))


def vec(o, name, ck):
    o.add(name, raw(ck)[0].shape, Q.F32, lambda: np.ascontiguousarray(f32(ck)))


def experts(o, name, pre, w, qt):   # w1 (up, [4096][768]) or w2 (down, [768][4096]) of all 512 as one [512][rows][k]
    ne = P["moe"]["num_experts"]
    rows, half = raw(f"{pre}.experts.0.{w}.weight")[0].shape
    shape = (ne, rows, half * 2)

    def make():
        def one(e):
            x, _ = raw(f"{pre}.experts.{e}.{w}.weight")
            s, _ = raw(f"{pre}.experts.{e}.{w}.weight_scale")
            x, s = np.asarray(x), np.asarray(s)
            return mx_ggml(x, s) if qt == Q.MXFP4 else quant(mx_f32(x, s), qt, False)   # one thread an expert
        return np.stack(list(pool.map(one, range(ne))))
    o.add(name, shape, qt, make)


def mixes(o, b, pre, kind, tag):   # a sublayer's read and write logits over the 3 streams
    vec(o, f"{b}.{tag}_read", f"{pre}.{kind}_connection.reader.read_logit")
    vec(o, f"{b}.{tag}_write", f"{pre}.{kind}_connection.writer.write_logit")
    vec(o, f"{b}.{tag}_retain", f"{pre}.{kind}_connection.writer.discount.retention_logit")


def blocks():   # (mixer M or *, its index, FFN E, - or None, the FFN's tensors' index)
    out, i = [], 0
    while i < NL:
        f = PAT[i + 1] if i + 1 < NL and PAT[i + 1] in "E-" else None
        assert PAT[i] in "M*"
        out.append((PAT[i], i, f, i if f == "E" else i + 1))
        i += 2 if f else 1
    return out


BLOCKS = blocks()
assert len(BLOCKS) == 40


def attention(o, b, pre):   # MQA layer: q, k, v, out (FP8 in Mistral's serving), its DSA indexer
    vec(o, f"{b}.attn_norm.weight", f"{pre}.attention_norm.weight")
    for t, c in (("attn_q", "wq"), ("attn_k", "wk"), ("attn_v", "wv"), ("attn_output", "wo")):
        mat(o, f"{b}.{t}.weight", f"{pre}.attention.{c}.weight")
    ix = f"{pre}.attention.indexer"
    vec(o, f"{b}.idx_q_norm.weight", f"{ix}.q_input_norm.weight")
    vec(o, f"{b}.idx_q_norm.bias", f"{ix}.q_input_norm.bias")
    mat(o, f"{b}.idx_q.weight", f"{ix}.wq_b.weight")
    mat(o, f"{b}.idx_k.weight", f"{ix}.wk.weight")
    vec(o, f"{b}.idx_k_norm.weight", f"{ix}.k_norm.weight")
    vec(o, f"{b}.idx_k_norm.bias", f"{ix}.k_norm.bias")
    mat(o, f"{b}.idx_w.weight", f"{ix}.weights_proj.weight", Q.F32)


def moe(o, b, pre, qt):   # latent MoE: router, the 768-wide experts' projections, the shared expert, the shortcut's norm
    vec(o, f"{b}.ffn_norm.weight", f"{pre}.ffn_norm.weight")
    mat(o, f"{b}.ffn_gate_inp.weight", f"{pre}.gate.weight", Q.F32)
    vec(o, f"{b}.exp_probs_b.bias", f"{pre}.router_biases")
    mat(o, f"{b}.ffn_latent_down.weight", f"{pre}.routed_expert_down_proj.weight")
    vec(o, f"{b}.ffn_latent_norm.weight", f"{pre}.routed_expert_norm.weight")
    mat(o, f"{b}.ffn_latent_up.weight", f"{pre}.routed_expert_up_proj.weight")
    experts(o, f"{b}.ffn_up_exps.weight", pre, "w1", qt)
    experts(o, f"{b}.ffn_down_exps.weight", pre, "w2", qt)
    mat(o, f"{b}.ffn_up_shexp.weight", f"{pre}.shared_experts.w1.weight")
    mat(o, f"{b}.ffn_down_shexp.weight", f"{pre}.shared_experts.w2.weight")
    vec(o, f"{b}.ffn_short_norm.weight", f"{pre}.shortcut_moe_pre_norm.weight")


def text_kv():
    m, g, x = P["moe"], P["gdp"], P["dsa"]
    return {
        "mistral5n.source": "mistralai/NemoChonk-Nano-95B-A7B-Preview@9cd610c3f4de49ebdaed5ca745acee74757713d6",
        "mistral5n.block_count": len(BLOCKS), "mistral5n.embedding_length": D, "mistral5n.layer_pattern": PAT,
        "mistral5n.block_mixers": "".join(b[0] for b in BLOCKS), "mistral5n.block_ffns": "".join(b[2] or "." for b in BLOCKS),
        "mistral5n.vocab_size": P["vocab_size"], "mistral5n.context_length": P["max_position_embeddings"],
        "mistral5n.rms_eps": float(P["norm_eps"]),
        "mistral5n.attention.head_count": P["n_heads"], "mistral5n.attention.head_count_kv": P["n_kv_heads"],
        "mistral5n.attention.key_length": P["head_dim"],
        "mistral5n.indexer.head_count": x["n_heads"], "mistral5n.indexer.key_length": x["head_dim"],
        "mistral5n.indexer.top_k": x["topk"], "mistral5n.indexer.sharing": x["sharing"],
        "mistral5n.indexer.norm_eps": float(x["norm_eps"]),
        "mistral5n.gdp.qk_heads": g["n_qk_heads"], "mistral5n.gdp.v_heads": g["n_v_heads"],
        "mistral5n.gdp.qk_length": g["qk_head_dim"], "mistral5n.gdp.v_length": g["v_head_dim"],
        "mistral5n.gdp.conv_kernel": g["conv_kernel_size"], "mistral5n.gdp.householder": g["num_householder"],
        "mistral5n.expert_count": m["num_experts"], "mistral5n.expert_used_count": m["num_experts_per_tok"],
        "mistral5n.expert_feed_forward_length": m["expert_hidden_dim"], "mistral5n.expert_latent_length": m["expert_latent_dim"],
        "mistral5n.expert_shared_count": m["num_shared_experts"], "mistral5n.expert_weights_scale": float(m["routed_scale"]),
        "mistral5n.feed_forward_length": P["hidden_dim"],
        "mistral5n.relu2_clamp": float(P["squared_relu_tanh_clamp_scale"]),
        "mistral5n.residual_streams": P["residual"]["wide_residual"]["num_residuals"],
    }


def text(path, qt):
    o = Out(path, text_kv())
    mat(o, "token_embd.weight", "tok_embeddings.weight")
    for n, (k, i, f, j) in enumerate(BLOCKS):
        b, pre = f"blk.{n}", f"layers.{i}"
        if k == "M":   # gated delta product
            vec(o, f"{b}.attn_norm.weight", f"{pre}.attention_norm.weight")
            for t, c in (("gdp_q", "wq"), ("gdp_k", "wk"), ("gdp_v", "wv"), ("gdp_gate", "wo_gate"), ("attn_output", "wo")):
                mat(o, f"{b}.{t}.weight", f"{pre}.attention.{c}.weight")
            for t, c in (("gdp_beta", "w_beta"), ("gdp_decay", "w_decay")):
                mat(o, f"{b}.{t}.weight", f"{pre}.attention.{c}.weight", Q.F32)
            for t in "qkv":
                mat(o, f"{b}.gdp_{t}_conv.weight", f"{pre}.attention.{t}_conv1d.weight", Q.F32)
            vec(o, f"{b}.gdp_a_log", f"{pre}.attention.decay.A_log")
            vec(o, f"{b}.gdp_dt_bias", f"{pre}.attention.decay.dt_bias")
            vec(o, f"{b}.gdp_norm.weight", f"{pre}.attention.o_norm.weight")
        else:   # sparse MQA
            attention(o, b, pre)
        mixes(o, b, pre, "attention", "attn")
        fp = f"layers.{j}"
        if f == "E":   # latent MoE, its router and experts on the block's input (the shortcut read)
            moe(o, b, fp, qt)
            vec(o, f"{b}.ffn_short_read", f"{fp}.shortcut_moe_reader.read_logit")
        elif f == "-":   # dense squared-ReLU FFN
            vec(o, f"{b}.ffn_norm.weight", f"{fp}.ffn_norm.weight")
            mat(o, f"{b}.ffn_up.weight", f"{fp}.ffn.ffn.w1.weight")
            mat(o, f"{b}.ffn_down.weight", f"{fp}.ffn.ffn.w2.weight")
        if f:
            mixes(o, b, fp, "ffn", "ffn")
    vec(o, "output_read", "wide_residual_readout.read_logit")
    vec(o, "output_norm.weight", "norm.weight")
    mat(o, "output.weight", "output.weight")
    o.write()


def mtp(path):   # the MTP layer: its attention and MoE as one layer, the projections in front of it
    t = P["mtp"]
    o = Out(path, {"mistral5n.mtp.depth": t["depth"], "mistral5n.mtp.layers": t["n_layers"]})
    vec(o, "mtp.enorm.weight", "mtp_norm_e.weight")
    vec(o, "mtp.hnorm.weight", "mtp_norm_h.weight")
    mat(o, "mtp.eh_proj.weight", "mtp_linear.weight")
    attention(o, "mtp.blk.0", "mtp_layers.0")
    moe(o, "mtp.blk.0", "mtp_layers.0", Q.MXFP4)
    vec(o, "mtp.norm.weight", "mtp_norm.weight")
    o.write()


def vision(path):   # Pixtral-style ViT, the 2 x 2 patch merger and the adapter, F16
    v = P["vision_encoder"]
    o = Out(path, {"clip.vision.block_count": v["num_hidden_layers"], "clip.vision.embedding_length": v["hidden_size"],
                   "clip.vision.feed_forward_length": v["intermediate_size"], "clip.vision.head_count": v["num_attention_heads"],
                   "clip.vision.image_size": v["image_size"], "clip.vision.patch_size": v["patch_size"],
                   "clip.vision.spatial_merge_size": v["spatial_merge_size"], "clip.vision.rope_theta": float(v["rope_theta"]),
                   "clip.vision.projection_dim": D, "clip.vision.image_token_id": v["image_token_id"],
                   "clip.vision.image_break_token_id": v["image_break_token_id"], "clip.vision.image_end_token_id": v["image_end_token_id"]})
    ve = "vision_encoder"
    mat(o, "v.patch_embd.weight", f"{ve}.patch_conv.weight", Q.F16)
    vec(o, "v.pre_ln.weight", f"{ve}.ln_pre.weight")
    for l in range(v["num_hidden_layers"]):
        b, pre = f"v.blk.{l}", f"{ve}.transformer.layers.{l}"
        for t, c in (("attn_q", "attention.wq"), ("attn_k", "attention.wk"), ("attn_v", "attention.wv"), ("attn_out", "attention.wo"),
                     ("ffn_gate", "feed_forward.w1"), ("ffn_down", "feed_forward.w2"), ("ffn_up", "feed_forward.w3")):
            mat(o, f"{b}.{t}.weight", f"{pre}.{c}.weight", Q.F16)
        vec(o, f"{b}.ln1.weight", f"{pre}.attention_norm.weight")
        vec(o, f"{b}.ln2.weight", f"{pre}.ffn_norm.weight")
    vec(o, "v.mm_norm.weight", "pre_mm_projector_norm.weight")
    mat(o, "mm.merge.weight", "patch_merger.merging_layer.weight", Q.F16)
    mat(o, "mm.1.weight", "vision_language_adapter.w_in.weight", Q.F16)
    mat(o, "mm.2.weight", "vision_language_adapter.w_out.weight", Q.F16)

    def row(t):   # a text token's embedding as the text model reads it (Q8_0): the encoder emits it at a row's end
        x = (np.asarray(raw("tok_embeddings.weight")[0][t], dtype=np.uint32) << 16).view(np.float32).reshape(-1, 32)
        d = np.abs(x).max(1, keepdims=True) / 127
        q = np.round(x / np.where(d == 0, 1, d))
        return np.ascontiguousarray((q * d.astype(np.float16).astype(np.float32)).reshape(-1))
    o.add("mm.img_break", (D,), Q.F32, lambda: row(v["image_break_token_id"]))
    o.add("mm.img_end", (D,), Q.F32, lambda: row(v["image_end_token_id"]))
    o.write()


if a.out:
    text(a.out, {"mxfp4": Q.MXFP4, "q3_K": Q.Q3_K, "q2_K": Q.Q2_K}[a.quant])
if a.mtp:
    mtp(a.mtp)
if a.vision:
    vision(a.vision)
