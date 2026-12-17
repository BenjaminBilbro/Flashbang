# A LoRA cut to the strongest directions of each matrix's update: s B A (s = alpha / rank) is factored again by SVD and
# kept to its top --rank, as lora_down / lora_up in BF16 with alpha = rank (so s = 1), --layers only, the rest left out.
# MOSS-Image's turbo LoRA (akhaliq's, rank 128, 1.19 GB in F32) cut to rank 8 is the app's (fe/src/loras.rs, DISTILLED):
# layers 24 - 41 hold 90% of its update and two directions 94% of theirs (RUNTIME.md 2.8).
#   python -I tool/lora_cut.py <in.safetensors> <out.safetensors> --rank 8 [--layers 0-41] [--source <what it is from>]
import argparse, json, re, struct
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--layers", default="0-9999")
ap.add_argument("--source", default="")
a = ap.parse_args()
l0, l1 = map(int, a.layers.split("-"))

f = open(a.src, "rb")
n = struct.unpack("<Q", f.read(8))[0]
head = json.loads(f.read(n))
head.pop("__metadata__", None)
mm = np.memmap(a.src, dtype=np.uint8, mode="r", offset=8 + n)
DT = {"F32": np.float32, "F16": np.float16}


def get(k):
    t = head[k]
    lo, hi = t["data_offsets"]
    if t["dtype"] == "BF16":
        return (np.frombuffer(mm[lo:hi], np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])
    return np.frombuffer(mm[lo:hi], DT[t["dtype"]]).astype(np.float32).reshape(t["shape"])


def bf16(x):   # round to nearest even
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


tensors = {}
for k in sorted(head):
    m = re.match(r"(.*\.(\d+)\..*\.)(lora_down|lora_A)\.weight$", k)
    if not m or not l0 <= int(m.group(2)) <= l1:
        continue
    pre, up = m.group(1), m.group(3).replace("down", "up").replace("A", "B")
    A, B = get(k).astype(np.float64), get(pre + up + ".weight").astype(np.float64)
    s = float(get(pre + "alpha").reshape(-1)[0]) / A.shape[0] if pre + "alpha" in head else 1.0
    qa, ra = np.linalg.qr(A.T)
    qb, rb = np.linalg.qr(B)
    u, sv, vt = np.linalg.svd(rb @ ra.T)   # s B A = (qb u) sv (qa vt^T)^T
    g = np.sqrt(sv[:a.rank] * s)
    tensors[pre + "lora_down.weight"] = bf16((g[:, None] * vt[:a.rank]) @ qa.T)
    tensors[pre + "lora_up.weight"] = bf16((qb @ u[:, :a.rank]) * g)
    tensors[pre + "alpha"] = np.array(a.rank, np.float32)

meta = {"source": a.source or a.src, "method": f"top {a.rank} SVD directions of each matrix's update, layers {a.layers}"}
hdr, off = {"__metadata__": meta}, 0
for k, x in tensors.items():
    hdr[k] = {"dtype": "BF16" if x.dtype == np.uint16 else "F32", "shape": list(x.shape), "data_offsets": [off, off + x.nbytes]}
    off += x.nbytes
hj = json.dumps(hdr, separators=(",", ":")).encode()
hj += b" " * (-len(hj) % 8)
with open(a.out, "wb") as o:
    o.write(struct.pack("<Q", len(hj)) + hj)
    for x in tensors.values():
        o.write(x.tobytes())
print(a.out, len(tensors) // 3, "matrices,", 8 + len(hj) + off, "bytes")
