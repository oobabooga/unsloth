"""torch.randn(shape, generator=torch.Generator('cuda').manual_seed(seed)) of a card with a given number of thread blocks, on the CPU.
PyTorch: DistributionTemplates.h (256 threads a block, blocks = min(SMs x threads per SM / 256, elements / 256), four values a turn), cuRAND Philox4x32-10, Box-Muller."""
import sys, numpy as np
M0, M1, W0, W1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57), 0x9E3779B9, 0xBB67AE85; LO = np.uint64(0xFFFFFFFF); S = np.uint64(32)


def philox(c0, c1, c2, c3, seed):
    k0, k1 = seed & 0xFFFFFFFF, seed >> 32
    for r in range(10):
        p0, p1 = M0 * c0, M1 * c2
        c0, c1, c2, c3 = (p1 >> S) ^ c1 ^ np.uint64(k0), p1 & LO, (p0 >> S) ^ c3 ^ np.uint64(k1), p0 & LO
        k0, k1 = (k0 + W0) & 0xFFFFFFFF, (k1 + W1) & 0xFFFFFFFF
    return c0, c1, c2, c3


def box(x, y, style = "cuda"):
    i = np.float32(2.3283064e-10); p = np.float32(1.46291807e-09); x, y = x.astype(np.float32), y.astype(np.float32)
    u, v = (x * i + i / np.float32(2), y * p + p / np.float32(2)) if style == "cuda" else (i + x * i, p + y * p)
    s = np.sqrt(np.float32(-2) * np.log(u)); return np.sin(v) * s, np.cos(v) * s


def randn(numel, seed, blocks, style = "cuda"):
    T = 256 * min(blocks, (numel + 255) // 256); turns = (numel - 1) // (4 * T) + 1; out = np.zeros(turns * 4 * T, np.float32); idx = np.arange(T, dtype = np.uint64)
    for t in range(turns):
        z = np.zeros(T, np.uint64); a, b, c, d = philox(z + np.uint64(t), z, idx, z, seed); q = (*box(a, b, style), *box(c, d, style))
        for j in range(4): out[(4 * t + j) * T:(4 * t + j + 1) * T] = q[j]
    return out[:numel]


if __name__ == "__main__":
    import torch
    k = torch.load(sys.argv[1], map_location = "cpu"); n = k["noise"].flatten().numpy(); print(k["noise"].shape, k["noise"].dtype, n[:8])
    f = randn(1 << 16, 42, 1 << 20); print("first turn", f[:8], randn(1 << 16, 42, 1 << 20, "roc")[:8])
    for st in ("cuda", "roc"):
        w = randn(256 * 8, 42, 8, st)[:2048]; m = np.abs(w[:512] - n[:512]).max(); print(st, "first 512 values differ at most by", m)
        # the second value of thread 0's first turn lies at 256 x blocks
        want = box(*[x.astype(np.uint64) for x in philox(*[np.zeros(512, np.uint64)] * 2, np.arange(512, dtype = np.uint64), np.zeros(512, np.uint64), 42)][:2], st)[1]
        for b in range(1, 2000):
            i = 256 * b
            if i + 256 <= len(n) and np.abs(n[i:i + 256] - want[:256]).max() < 1e-3: print("blocks", b); r = randn(len(n), 42, b, st); print("whole noise: largest difference", np.abs(r - n).max(), "mean", np.abs(r - n).mean()); break
