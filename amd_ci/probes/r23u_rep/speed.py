"""GB/s of whole-model moves, no shortage: PyTorch's own copy against copies through pinned buffers. 4 GB in 37 MiB and 2 MiB tensors; to RAM always into fresh memory, as Module.to does."""
import json, os, sys, time, torch
DRY = os.environ.get("R22S_DRY"); DEV = "cpu" if DRY else "cuda"; MIB = 1 << 20; TOTAL = (100 if DRY else 4096) * MIB; sync = (lambda: None) if DRY else torch.cuda.synchronize; r = {}
def one(size):
    buf = torch.empty(size * MIB, dtype = torch.uint8, pin_memory = not DRY)
    def go(s, to):
        d = torch.empty_like(s, device = to)
        for o in range(0, s.numel(), buf.numel()): k = min(buf.numel(), s.numel() - o); buf[:k].copy_(s[o:o + k]); d[o:o + k].copy_(buf[:k])
        return d
    return go
def two(size):   # the CPU fills one buffer while the GPU reads the other
    P = [torch.empty(size * MIB, dtype = torch.uint8, pin_memory = not DRY) for _ in range(2)]; ev = [None, None]; st = [0]
    def go(s, to):
        d = torch.empty_like(s, device = to); J = [(o, min(P[0].numel(), s.numel() - o)) for o in range(0, s.numel(), P[0].numel())]
        def event():
            if DRY: return None
            e = torch.cuda.Event(); e.record(); return e
        if to != "cpu":
            for o, k in J:
                q = st[0]; st[0] ^= 1
                if ev[q]: ev[q].synchronize()
                P[q][:k].copy_(s[o:o + k]); d[o:o + k].copy_(P[q][:k], non_blocking = True); ev[q] = event()
        else:
            for z, (o, k) in enumerate(J):
                P[z & 1][:k].copy_(s[o:o + k], non_blocking = True); ev[z & 1] = event()
                if z: o1, k1 = J[z - 1]; e = ev[(z - 1) & 1]; e and e.synchronize(); d[o1:o1 + k1].copy_(P[(z - 1) & 1][:k1])
                if z == len(J) - 1: e = ev[z & 1]; e and e.synchronize(); d[o:o + k].copy_(P[z & 1][:k])
        return d
    return go
def pinned(s, to): return torch.empty(s.numel(), dtype = s.dtype, pin_memory = not DRY).copy_(s) if to == "cpu" else s.to(to)
A = {"plain": lambda s, to: s.to(to, copy = True), **({} if sys.argv[2] == "setting" else {"one buffer 8 MiB": one(8), "one buffer 64 MiB": one(64), "two buffers 8 MiB": two(8), "two buffers 32 MiB": two(32), "RAM copy pinned": pinned})}
for piece in (37, 2):
    H = [torch.randint(0, 256, (piece * MIB + 64,), dtype = torch.uint8) for _ in range(TOTAL // (piece * MIB))]; n = sum(h.numel() for h in H) / 2**30
    for th in ((2,) if DRY else (8, 16)):
        torch.set_num_threads(th)
        for rep in range(4):
            for name, f in A.items():
                sync(); t = time.time(); G = [f(h, DEV) for h in H]; sync(); u = time.time() - t; t = time.time(); K = [f(x, "cpu") for x in G]; sync(); w = time.time() - t; ok = all(torch.equal(x, h) for x, h in zip(K, H)); del G, K
                q = r.setdefault(f"{name} | {piece} MiB tensors | {th} threads", {"up": [], "down": [], "right": True}); q["up"].append(round(n / u, 1)); q["down"].append(round(n / w, 1)); q["right"] &= ok
        open(sys.argv[1], "w").write(json.dumps(r))
