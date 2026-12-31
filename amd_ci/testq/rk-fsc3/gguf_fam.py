# gguf_fam.py HEAD.xz OUT.gguf : a released GGUF's first blocks: real names, shapes, types and small tensors; large tensors with random codes; the n-gram table is a hole in the file (zero rows)
import lzma, os, pickle, struct, sys, numpy as np
d = pickle.loads(lzma.open(sys.argv[1]).read()); out = sys.argv[2]; r = np.random.default_rng(0)
SZ = {0: (1, 4), 1: (1, 2), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98), 21: (256, 110), 19: (256, 50), 20: (32, 18), 22: (256, 82), 23: (256, 136), 42: (64, 18), 7: (32, 24), 39: (32, 17), 40: (64, 36)}
# type: [(byte of the block, half float written there)]: sizes that give weights of about 0.02
D = {19: [(0, 2.5e-3)], 16: [(0, 4e-4)], 17: [(0, 4e-4)], 22: [(0, 4e-4)], 18: [(0, 1e-4)], 21: [(0, 1e-4)], 23: [(0, 1e-5)], 12: [(0, 8e-5), (2, 6.4e-4)], 13: [(0, 4e-5), (2, 6.4e-4)], 14: [(208, 2e-5)], 8: [(0, 3e-4)], 42: [(0, 1.5e-2)], 20: [(0, 3e-4)], 7: [(0, 1.3e-3), (2, -0.02)], 10: [(80, 8e-4), (82, 1.2e-3)], 11: [(108, 2e-4)], 39: [], 40: []}
B = {39: [(0, 121)], 40: [(i, 6) for i in range(4)]}   # exponent byte of MXFP4; FP8 scales of NVFP4
info, off, at = b"", 0, []
for n, dims, t, size in d["tensors"]:
    k = n.encode(); info += struct.pack("<Q", len(k)) + k + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", t, off); at.append(off); off += -(-size // 32) * 32
head = b"GGUF" + struct.pack("<IQQ", 3, len(at), d["nk"]) + d["kvb"] + info; head += b"\0" * (-len(head) % 32); made = 0
with open(out, "wb") as f:
    f.write(head); f.truncate(len(head) + off); pool = {}
    for (n, dims, t, size), o in zip(d["tensors"], at):
        if n == "per_layer_token_embd.weight": continue
        f.seek(len(head) + o); made += size
        if n in d["real"]: f.write(d["real"][n]); continue
        if n.endswith("ffn_gate_inp.weight") and t in (0, 30):   # uneven routes: the expert cache then hits as often as on real text (temp/GRW/kit/calib.py)
            h, x = dims[0], dims[1]; v = r.standard_normal((x, h), dtype = np.float32) * (1.0 if "g26" in sys.argv[1] else 0.02) * np.exp(0.55 * r.standard_normal((x, 1), dtype = np.float32)); f.write(v.tobytes() if t == 0 else (v.view(np.uint32) >> 16).astype(np.uint16).tobytes()); continue
        if t == 0: f.write((r.standard_normal(size // 4, dtype = np.float32) * 0.02).tobytes()); continue
        if t == 30: f.write((((r.standard_normal(size // 2, dtype = np.float32) * 0.02).view(np.uint32) >> 16).astype(np.uint16)).tobytes()); continue
        w = SZ[t][1]
        if t not in pool:   # 32 MB of random blocks per type, written again and again at another start
            a = r.integers(0, 256, (2**25 // w, w), dtype = np.uint8)
            for b, x in D[t]: a[:, b:b + 2] = np.frombuffer(np.float16(x).tobytes(), dtype = np.uint8)
            for b, x in B.get(t, []): a[:, b] = x
            pool[t] = a
        a, left = pool[t], size // w
        while left: s = int(r.integers(0, len(a) // 2)); c = min(left, len(a) - s); f.write(a[s:s + c].tobytes()); left -= c
print("MADE", out, round(made / 2**30, 2), "GiB", len(at), "tensors", round(off / 2**30, 1), "GiB with the hole", flush = True)
