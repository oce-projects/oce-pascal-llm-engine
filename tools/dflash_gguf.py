#!/usr/bin/env python3
"""dflash_gguf.py 1.0.0 - a DFlash or DFlash 2 draft model (safetensors) as a GGUF file, 8 bits a weight.

    python3 tools/dflash_gguf.py DRAFT_DIR TARGET.gguf OUT.gguf

DRAFT_DIR holds config.json and model.safetensors, as published by the draft's authors. TARGET.gguf is the model it drafts for: its
tokenizer is copied. Tensor and key names are those of llama.cpp (architecture `dflash`), so both engines read the file.
The matrices become Q8_0, vectors stay f32. A draft model never changes a reply: the big model checks each of its tokens. Needs numpy."""
import json, mmap, os, struct, sys
import numpy as np

if len(sys.argv) != 4:
    sys.exit(__doc__)
src, target, out = sys.argv[1:]
cfg = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
dc = cfg.get("dflash_config", {})
get = lambda k, d=None: dc.get(k, cfg.get(k, d))

# ---------------------------------------------------------------- the target's tokenizer keys, as they stand in its file
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def tokenizer_keys(path):
    with open(path, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        p, keys = 24, []
        def skip(t, p):
            if t == 8:
                return p + 8 + struct.unpack_from("<Q", m, p)[0]
            if t == 9:
                e, n = struct.unpack_from("<IQ", m, p)
                p += 12
                if e in SIZE:
                    return p + n * SIZE[e]
                for _ in range(n):
                    p = skip(e, p)
                return p
            return p + SIZE[t]
        for _ in range(struct.unpack_from("<Q", m, 16)[0]):
            a = p
            n = struct.unpack_from("<Q", m, p)[0]
            name = m[p + 8:p + 8 + n].decode()
            p += 8 + n
            t = struct.unpack_from("<I", m, p)[0]
            p = skip(t, p + 4)
            if name.startswith("tokenizer.") and name != "tokenizer.ggml.mask_token_id" and not name.startswith("tokenizer.chat"):
                keys.append(m[a:p])
        return keys

# ---------------------------------------------------------------- the draft's tensors
f = open(os.path.join(src, "model.safetensors"), "rb")
hl = struct.unpack("<Q", f.read(8))[0]
head = json.loads(f.read(hl))
raw = np.memmap(os.path.join(src, "model.safetensors"), dtype=np.uint8, mode="r", offset=8 + hl)
def tensor(v):
    a, b = v["data_offsets"]
    x = raw[a:b]
    if v["dtype"] == "BF16":
        x = (np.frombuffer(x.tobytes(), "<u2").astype(np.uint32) << 16).view(np.float32)
    elif v["dtype"] == "F32":
        x = np.frombuffer(x.tobytes(), "<f4")
    elif v["dtype"] == "F16":
        x = np.frombuffer(x.tobytes(), "<f2").astype(np.float32)
    else:
        sys.exit("unknown type " + v["dtype"])
    return x.reshape(v["shape"])
TOP = {"fc": "fc", "hidden_norm": "enc.output_norm", "norm": "output_norm", "lm_head": "output", "embed_tokens": "token_embd",
       "candidate_selector.predecessor_codebook": "selector_predecessor", "candidate_selector.successor_codebook": "selector_successor",
       "candidate_selector.hidden_projection": "selector_hidden"}
LAYER = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
         "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
         "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
         "attention_conv.base_kernel": "attn_conv_base", "attention_conv.kernel_projection": "attn_conv_proj",
         "mlp_conv.base_kernel": "ffn_conv_base", "mlp_conv.kernel_projection": "ffn_conv_proj"}
def rename(n):
    n = n.removeprefix("model.")
    base, end = (n.rsplit(".", 1) if n.rsplit(".", 1)[-1] in ("weight", "bias") else (n, "weight"))
    if base.startswith("layers."):
        _, i, rest = base.split(".", 2)
        return "blk.%s.%s.%s" % (i, LAYER[rest], end)
    return TOP[base] + "." + end
def q8_0(x):
    b = x.reshape(-1, 32)
    d = np.abs(b).max(axis=1) / 127.0
    with np.errstate(divide="ignore"):
        i = np.where(d > 0, 1.0 / d, 0.0).astype(np.float32)
    v = b * i[:, None]
    q = np.trunc(v + np.copysign(0.5, v)).astype(np.int8)
    o = np.empty(len(b), dtype=[("d", "<f2"), ("q", "i1", 32)])
    o["d"], o["q"] = d, q
    return o.tobytes()
tensors = []
for n, v in sorted(head.items()):
    if n == "__metadata__":
        continue
    x = tensor(v)
    quant = x.ndim == 2 and x.shape[1] % 32 == 0
    tensors.append((rename(n), x.shape[::-1], 8 if quant else 0, q8_0(x) if quant else x.astype("<f4").tobytes()))

# ---------------------------------------------------------------- the file
def text(s):
    s = s.encode()
    return struct.pack("<Q", len(s)) + s
def key(k, t, v):
    if t == 8:
        return text(k) + struct.pack("<I", 8) + text(v)
    if isinstance(v, (list, tuple)):
        fmt = {4: "I", 5: "i", 7: "?"}[t]
        return text(k) + struct.pack("<IIQ", 9, t, len(v)) + struct.pack("<%d%s" % (len(v), fmt), *v)
    return text(k) + struct.pack("<I" + {4: "I", 6: "f", 7: "?"}[t], t, v)
heads, n_embd = cfg["num_attention_heads"], cfg["hidden_size"]
hd = cfg.get("head_dim") or n_embd // heads
rope = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
A = "dflash."
kv = [key("general.architecture", 8, "dflash"), key("general.name", 8, os.path.basename(os.path.abspath(src))), key("general.file_type", 4, 7),
      key(A + "block_count", 4, cfg["num_hidden_layers"]), key(A + "context_length", 4, cfg["max_position_embeddings"]),
      key(A + "embedding_length", 4, n_embd), key(A + "feed_forward_length", 4, cfg["intermediate_size"]),
      key(A + "attention.head_count", 4, heads), key(A + "attention.head_count_kv", 4, cfg["num_key_value_heads"]),
      key(A + "attention.key_length", 4, hd), key(A + "attention.value_length", 4, hd),
      key(A + "attention.layer_norm_rms_epsilon", 6, cfg["rms_norm_eps"]),
      key(A + "rope.freq_base", 6, float(cfg.get("rope_theta") or rope.get("rope_theta"))),
      key(A + "block_size", 4, get("block_size", 16)), key(A + "target_layers", 4, [i + 1 for i in get("target_layer_ids")]),
      key("tokenizer.ggml.mask_token_id", 4, get("mask_token_id"))]
if rope.get("rope_type", rope.get("type")) == "yarn":
    kv += [key(A + "rope.scaling.type", 8, "yarn"), key(A + "rope.scaling.factor", 6, float(rope["factor"])),
           key(A + "rope.scaling.original_context_length", 4, rope["original_max_position_embeddings"])]
if cfg.get("use_sliding_window") and cfg.get("sliding_window"):
    kv += [key(A + "attention.sliding_window", 4, cfg["sliding_window"]),
           key(A + "attention.sliding_window_pattern", 7, [t == "sliding_attention" for t in cfg["layer_types"]])]
if cfg.get("is_causal", dc.get("causal")) is not None:
    kv.append(key(A + "attention.causal", 7, bool(cfg.get("is_causal", dc.get("causal")))))
if "conv_kernel_size" in dc:
    kv += [key(A + k, 4, dc[k]) for k in ("conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k")]
if get("feature_tap_mode"):
    kv.append(key(A + "target_feature_tap", 8, {"hc_mean": "layer_input", "attn_mix": "attn_input"}[get("feature_tap_mode")]))
kv += tokenizer_keys(target)
info, off = b"", 0
for n, shape, t, data in tensors:
    info += text(n) + struct.pack("<I", len(shape)) + struct.pack("<%dQ" % len(shape), *shape) + struct.pack("<IQ", t, off)
    off += (len(data) + 31) // 32 * 32
with open(out, "wb") as o:
    o.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + info)
    o.write(b"\0" * (-o.tell() % 32))
    for n, shape, t, data in tensors:
        o.write(data + b"\0" * (-len(data) % 32))
print("%s: %d tensors, %.2f GB" % (out, len(tensors), os.path.getsize(out) / 1e9))
