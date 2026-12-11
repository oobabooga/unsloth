"""Classify the MTP head of a local Qwen4-35B-A3B GGUF (shard holding blk.40) as old / new / unknown.
Reads the GGUF header plus 512 bytes. usage: python -I detect_mtp_version.py FILE.gguf [...]"""
import hashlib, os, struct, sys
TENSOR = b"blk.40.indexer.k_norm.weight"  # F32 [128] = 512 bytes, F32 in every published quant
FP = {"c5c5166e08c3984b9d4fdbc0fda8af46428bc459c896e584fcb279e39ce7e53c": "old",   # 12-04 release
      "871dd0254ed1662b16a25c1c3db349da073d8f11723a8dd15480397c016ade0b": "new"}   # 12-07 regraft
FIX = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

def classify(path):
    with open(path, "rb") as f:
        r = lambda n: f.read(n)
        u = lambda fmt: struct.unpack(fmt, r(struct.calcsize(fmt)))
        if r(4) != b"GGUF": return "not-gguf"
        _ver, nt, nkv = u("<IQQ"); align = 32
        def skip(t):
            if t in FIX: f.seek(FIX[t], 1)
            elif t == 8: f.seek(u("<Q")[0], 1)
            elif t == 9:
                et, n = u("<IQ")
                if et in FIX: f.seek(n * FIX[et], 1)
                else:
                    for _ in range(n): skip(et)
            else: raise ValueError(f"bad kv type {t}")
        for _ in range(nkv):
            key = r(u("<Q")[0]); t = u("<I")[0]
            if key == b"general.alignment" and t == 4: align = u("<I")[0]
            else: skip(t)
        hit = None
        for _ in range(nt):
            name = r(u("<Q")[0]); nd = u("<I")[0]; dims = u(f"<{nd}Q"); typ, off = u("<IQ")
            if name == TENSOR: hit = (typ, dims, off)
        if hit is None: return "no-mtp-tensor"
        if hit[0] != 0 or hit[1] != (128,): return f"unknown (type={hit[0]} shape={hit[1]})"
        data = f.tell() + (-f.tell()) % align
        f.seek(data + hit[2]); h = hashlib.sha256(r(512)).hexdigest()
        return FP.get(h, f"unknown sha256={h}")

if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(f"{classify(p)}\t{p}")
