"""Speed of the card's memory in the state the PC is in: 24 GB of tensors in this new process. usage: cardbench.py LABEL [map=FILE,FILE..]"""
import json, mmap, sys, time, torch
lab = sys.argv[1]; pre = next((float(a[4:]) for a in sys.argv[2:] if a.startswith("pre=")), 0)
if pre:
    import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import coldmem; print("PRE " + json.dumps(coldmem.touch(pre)), flush=True)
maps = next((a[4:].split(",") for a in sys.argv[2:] if a.startswith("map=")), []); G = 2**30; d = "cuda"
def tm(f, n=5):
    f(); torch.cuda.synchronize(); r = []
    for _ in range(n): t = time.perf_counter(); f(); torch.cuda.synchronize(); r.append(time.perf_counter() - t)
    return sorted(r)[n // 2]
out = {"label": lab}; t = time.perf_counter(); ts = []; keep = []
if maps:      # as a load does: the file mapping comes in while the card's memory is taken
    pin = torch.empty(64 << 20, dtype=torch.uint8).pin_memory()
    for p in maps:
        f = open(p, "rb"); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); keep.append((f, m)); src = torch.frombuffer(m, dtype=torch.uint8); n = src.numel() // (256 << 20)
        for i in range(n):
            if len(ts) >= 96: break
            x = torch.empty(64 << 20, dtype=torch.float32, device=d); v = x.view(torch.uint8)
            for j in range(4): pin.copy_(src[(i * 4 + j) << 26: (i * 4 + j + 1) << 26]); v[j << 26: (j + 1) << 26].copy_(pin)
            x.nan_to_num_(0, 0, 0); ts.append(x)
else:
    for i in range(96): x = torch.empty(64 << 20, dtype=torch.float32, device=d); x.fill_(1.0); ts.append(x)
torch.cuda.synchronize(); out.update(alloc_s=round(time.perf_counter() - t, 2), gib=len(ts) / 4)
s = tm(lambda: [x.sum() for x in ts]); out["read_gbs"] = round(len(ts) * .25 * G / s / 1e9, 1)
half = len(ts) // 2; s = tm(lambda: [ts[i + half].copy_(ts[i]) for i in range(half)]); out["copy_gbs"] = round(half * .5 * G / s / 1e9, 1)
idx = torch.randint(0, 64 << 20, (8 << 20,), device=d); s = tm(lambda: [x[idx] for x in ts[:16]]); out["gather_ms"] = round(s / 16 * 1e3, 2)
a = torch.randn(2048, 2048, device=d, dtype=torch.float16); s = tm(lambda: [a @ a for _ in range(50)]); out["matmul_small_ms"] = round(s / 50 * 1e3, 3)
w = [x[:6144 * 6144 // 2].view(torch.float16).view(6144, 6144) for x in ts[:40]]; h = torch.randn(4096, 6144, device=d, dtype=torch.float16); s = tm(lambda: [h @ y for y in w]); out["linear_many_ms"] = round(s / 40 * 1e3, 3)
try:
    q = torch.randn(1, 48, 4096, 128, device=d, dtype=torch.float16); s = tm(lambda: torch.nn.functional.scaled_dot_product_attention(q, q, q)); out["sdpa_ms"] = round(s * 1e3, 2)
except Exception as e: out["sdpa_error"] = repr(e)[:200]
print("CARDBENCH " + json.dumps(out), flush=True)
