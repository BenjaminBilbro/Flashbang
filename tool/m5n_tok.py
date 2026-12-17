# tekken.json (v15) -> Hugging Face tokenizers tokenizer.json: byte-level BPE, ids = rank + 1000, the 1000 special
# tokens as added special tokens 0..999, merges reconstructed from the ranks (every split of a token into two vocab
# tokens, ordered by the merged token's rank, then the halves' ranks), the tekken split regex, no post-processor
#   python -I tool/m5n_tok.py <tekken.json> <tokenizer.json>   (tool/model_zip.py: Mistral 5 Nano's packages' tokenizer)
import base64, json, sys
from collections import Counter

src, out = sys.argv[1], sys.argv[2]
d = json.load(open(src, encoding="utf-8"))
cfg = d["config"]
nspec = cfg["default_num_special_tokens"]
inner = cfg["default_vocab_size"] - nspec
assert cfg["version"] == "v15" and nspec == 1000 and inner == len(d["vocab"]) == 261144, cfg


def bytes_to_unicode():   # GPT-2's byte <-> printable character map, as tokenizers' ByteLevel
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


B2U = bytes_to_unicode()
ranks = {}
for i, t in enumerate(d["vocab"][:inner]):
    assert t["rank"] == i
    b = base64.b64decode(t["token_bytes"])
    assert b not in ranks, ("duplicate token bytes", i, b)
    assert i >= 256 or b == bytes([i])
    ranks[b] = i


def bl(b):
    return "".join(B2U[x] for x in b)


vocab = {bl(b): r + nspec for b, r in ranks.items()}
specials = sorted(d["special_tokens"], key=lambda t: t["rank"])
assert [t["rank"] for t in specials] == list(range(nspec))
clash = [t["token_str"] for t in specials if t["token_str"] in vocab]
assert not clash, clash
# the specials in the model's vocab too: tokenizers numbers an added token missing from it after the vocab (its "id"
# ignored). Text never reaches them: the split pattern breaks every special's string apart, and no merge yields one
vocab.update({t["token_str"]: t["rank"] for t in specials})
assert sorted(vocab.values()) == list(range(nspec + inner))

merges = []
for b, r in ranks.items():
    if len(b) < 2:
        continue
    local = []
    for k in range(1, len(b)):
        lr, rr = ranks.get(b[:k]), ranks.get(b[k:])
        if lr is not None and rr is not None:
            local.append((r, lr, rr, b[:k], b[k:]))
    assert local, ("token not reachable by a merge", r, b)
    merges += local
merges.sort()
print("tokens", len(ranks), "merges", len(merges), "max splits for one token", max(Counter(m[0] for m in merges).values()))

tok = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [{"id": t["rank"], "content": t["token_str"], "single_word": False, "lstrip": False, "rstrip": False,
                      "normalized": False, "special": True} for t in specials],
    "normalizer": None,
    "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": cfg["pattern"]}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
    "post_processor": None,
    "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
    "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
              "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
              "vocab": vocab, "merges": [[bl(m[3]), bl(m[4])] for m in merges]},
}
with open(out, "w", encoding="utf-8", newline="\n") as f:
    json.dump(tok, f, ensure_ascii=False, separators=(",", ":"))
print("wrote", out)
