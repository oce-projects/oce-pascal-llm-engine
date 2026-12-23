#!/usr/bin/env python3
"""qwen36_gguf.py 1.0.0 - Ollama's file of Qwen3.5 / 3.6-35B-A3B under llama.cpp's names, draft layer included.

    python3 tools/qwen36_gguf.py OLLAMA_BLOB OUT.gguf

Ollama's file does not open in llama.cpp (3 rope sections where it wants 4, its own names for the draft layer, the vision
tensors inside). The weights are copied byte for byte. Only the draft layer's three outer norms change: the checkpoint stores
its RMS norms minus 1, converters add the 1, and Ollama's leaves these three as they are.
This repository's engine reads both files; llama.cpp only the new one. Standard library only.
"""
import array, re, struct, sys

SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 30: (1, 2)}   # type: weights a block, bytes a block (F32, F16, Q8_0, BF16)
A = "qwen35moe."


def main(src, dst):
    f = open(src, "rb")
    u = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
    text = lambda: f.read(u("Q")[0])
    magic, version, n_tensors, n_kv = u("4sIQQ")
    if magic != b"GGUF":
        sys.exit("not a GGUF file: " + src)
    kv, align = {}, 32
    for _ in range(n_kv):
        key = text().decode()
        start = f.tell()
        kind, = u("I")
        if kind == 8:
            text()
        elif kind == 9:
            of, n = u("IQ")
            if of == 8:
                for _ in range(n):
                    text()
            else:
                f.seek(SIZE[of] * n, 1)
        else:
            f.seek(SIZE[kind], 1)
        end = f.tell()
        f.seek(start)
        kv[key] = f.read(end - start)
    if kv["general.architecture"][12:] != b"qwen35moe":
        sys.exit("not a qwen35moe file")
    if "general.alignment" in kv:
        align = struct.unpack("<I", kv["general.alignment"][4:])[0]
    tensors = []
    for _ in range(n_tensors):
        name = text().decode()
        ne = u("%dQ" % u("I")[0])
        kind, offset = u("IQ")
        tensors.append((name, ne, kind, offset))
    base = (f.tell() + align - 1) // align * align

    layers = struct.unpack("<I", kv[A + "block_count"][4:])[0]
    outer = {"mtp.fc.weight": ("nextn.eh_proj.weight", False), "mtp.norm.weight": ("nextn.shared_head_norm.weight", True),
             "mtp.pre_fc_norm_embedding.weight": ("nextn.enorm.weight", True), "mtp.pre_fc_norm_hidden.weight": ("nextn.hnorm.weight", True)}
    out, draft = [], False
    for name, ne, kind, offset in tensors:
        add1 = False
        if name.startswith("v.") or name.startswith("mm."):
            continue
        if name in outer:
            name, add1 = "blk.%d.%s" % (layers, outer[name][0]), outer[name][1]
            draft = True
        name = re.sub(r"^mtp\.layers\.0\.", "blk.%d." % layers, name)
        if name.startswith("mtp."):
            sys.exit("unknown tensor " + name)
        if name.endswith(".ssm_dt"):
            name += ".bias"
        if name.endswith("ffn_gate_inp_shexp.weight"):
            ne = ne[:1]
        n = 1
        for x in ne:
            n *= x
        if kind not in BLOCK:
            sys.exit("%s: type %d" % (name, kind))
        out.append((name, ne, kind, offset, n // BLOCK[kind][0] * BLOCK[kind][1], add1))

    for key in list(kv):
        if key.startswith(A + "vision") or key in (A + "mrope_sections", A + "image_token_id", A + "ssm.v_head_reordered"):
            del kv[key]
    sections = [11, 11, 10, 0]
    kv[A + "rope.dimension_sections"] = struct.pack("<IIQ4i", 9, 5, 4, *sections)
    heads = kv[A + "attention.head_count_kv"]
    if struct.unpack("<I", heads[:4])[0] == 9:   # one number a layer, 0 in the recurrent ones: the attention layers' number
        of, n = struct.unpack("<IQ", heads[4:16])
        kv[A + "attention.head_count_kv"] = struct.pack("<II", 4, max(struct.unpack("<%dI" % n, heads[16:16 + 4 * n])))
    if draft:
        kv[A + "block_count"] = struct.pack("<II", 4, layers + 1)
        kv[A + "nextn_predict_layers"] = struct.pack("<II", 4, 1)

    pad = lambda n: -n % align
    with open(dst, "wb") as o:
        s = lambda b: struct.pack("<Q", len(b)) + b
        o.write(struct.pack("<4sIQQ", b"GGUF", 3, len(out), len(kv)))
        for key, raw in kv.items():
            o.write(s(key.encode()) + raw)
        at = 0
        for name, ne, kind, _, nbytes, _ in out:
            o.write(s(name.encode()) + struct.pack("<I%dQIQ" % len(ne), len(ne), *ne, kind, at))
            at += nbytes + pad(nbytes)
        o.write(b"\0" * pad(o.tell()))
        for name, _, kind, offset, nbytes, add1 in out:
            f.seek(base + offset)
            if add1:
                if kind != 0:
                    sys.exit(name + ": a norm that is not F32")
                v = array.array("f", f.read(nbytes))
                o.write(array.array("f", [x + 1.0 for x in v]).tobytes())
            else:
                left = nbytes
                while left:
                    b = f.read(min(left, 1 << 26))
                    if not b:
                        sys.exit("the file ends inside " + name)
                    o.write(b)
                    left -= len(b)
            o.write(b"\0" * pad(nbytes))
    print("%d tensors, %d settings, draft layer: %s -> %s" % (len(out), len(kv), "yes" if draft else "no", dst))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
