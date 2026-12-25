"""rocm_repro.py plus canaries: ordinary RAM with a known pattern that the program itself never changes. beside: there before the copies to RAM; after: allocated and filled right after such a copy returned; file: pages of a file mapped read-only."""
import json, mmap, os, sys, threading, time
import torch
DRY = os.environ.get("R22S_DRY"); DEV = "cpu" if DRY else "cuda"; MIB = 1 << 20; GB = 1 << 30; torch.set_num_threads(2 if DRY else 8)
out, path = sys.argv[1:3]; r = {"env": os.environ.get("GPU_PINNED_MIN_XFER_SIZE"), "checks": []}
def save(): open(out, "w").write(json.dumps(r))
def available(): return next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
low = [1 << 60]
def guard():
    while True:
        a = available(); low[0] = min(low[0], a)
        if a < GB: r["stopped"] = "less than 1 GB of RAM left"; save(); os._exit(3)
        time.sleep(0.05)
threading.Thread(target = guard, daemon = True).start(); sync = (lambda: None) if DRY else torch.cuda.synchronize; clear = (lambda: None) if DRY else torch.cuda.empty_cache
def weight(i, n): return torch.randint(0, 256, (n,), dtype = torch.uint8, device = DEV, generator = torch.Generator(DEV).manual_seed(i))
def pattern(k, n): return torch.arange(n // 8, dtype = torch.int64) * 2 + 1 + (k + 1) * (1 << 40)   # names its canary and its place
C = {"beside": [], "after": [], "file": []}
def add(kind, n): C[kind].append(pattern(len(C[kind]) + {"beside": 0, "after": 100000}[kind], n))
def check(when):
    x = {"when": when, "bytes": {}, "changed": []}
    for kind, L in C.items():
        x["bytes"][kind] = sum(c.numel() * 8 for c in L)
        for k, c in enumerate(L):
            good = pattern(k + {"beside": 0, "after": 100000, "file": 200000}[kind], c.numel() * 8); bad = (c != good).nonzero().view(-1)
            if bad.numel():
                at = c.data_ptr() % 4096; pages = torch.unique((bad * 8 + at) // 4096); g = c[int(bad[0])].clone().view(1).view(torch.uint8).to(DEV); of = []
                if len(x["changed"]) < 6:
                    for i, n in enumerate(sizes):
                        w = weight(i, n); q = w[:-7] == g[0]
                        for z in range(1, 8): q &= w[z:n - 7 + z] == g[z]
                        of += [[i, int(o)] for o in q.nonzero().view(-1)[:2]]
                x["changed"].append({"kind": kind, "canary": k, "size": c.numel() * 8, "words": int(bad.numel()), "pages": int(pages.numel()), "first": int(bad[0]) * 8, "host_at": at, "weight_at": of, "value": c[int(bad[0])].item()})
                if kind != "file": c.copy_(good)
    r["checks"].append(x); save(); return x
sizes = [(37 * MIB) + 512 * (i % 7) for i in range(4 if DRY else 320)] + [(4096 << (i % 9)) + 64 * (i % 5) for i in range(40 if DRY else 1200)]
FILE = (64 if DRY else 2048) * MIB; PIECE = 16 * MIB
with open(path, "wb") as f:
    for k in range(FILE // PIECE): f.write(pattern(200000 + k, PIECE).numpy().tobytes())
    f.flush(); os.fsync(f.fileno())
fd = os.open(path, os.O_RDONLY); import ctypes; libc = ctypes.CDLL(None, use_errno = True); libc.mmap.restype = ctypes.c_void_p; libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
base = libc.mmap(None, FILE, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0); C["file"] = [torch.frombuffer((ctypes.c_ubyte * PIECE).from_address(base + k * PIECE), dtype = torch.int64) for k in range(FILE // PIECE)]
ballast = []
if not DRY: free, _ = torch.cuda.mem_get_info(); ballast = [torch.full((GB,), 7, dtype = torch.uint8, device = "cuda") for _ in range(max(0, free - 28 * GB) // GB)]
model = [weight(i, n) for i, n in enumerate(sizes)]
def trip(decode, canaries):
    for i, t in enumerate(model):
        model[i] = t.to("cpu", copy = True)
        if canaries and sizes[i] > MIB: add("after", 6 * MIB if sizes[i] > 8 * MIB else 4 * MIB); add("after", 200 * 1024)   # one large block of its own, one from the heap
    del t; clear()
    if canaries: check("after the copies")
    work = [torch.full((GB,), 3, dtype = torch.uint8, device = DEV) for _ in range(decode)]; sync(); time.sleep(1); del work; clear()
    if canaries: check("after the decode")
    for i, t in enumerate(model): model[i] = t.to(DEV, copy = True)
    del t; sync(); bad = 0
    for i, t in enumerate(model):
        good = weight(i, sizes[i])
        if not torch.equal(t, good): bad += 1; model[i] = good
    return bad
r["wrong_calm"] = trip(0, False)
for _ in range(8 if DRY else 128): add("beside", 4 * MIB)
hog = torch.ones(max(0, (0 if DRY else available() - 21 * GB)), dtype = torch.uint8)
def use():
    while True:
        for s in range(0, hog.numel(), 1 << 28): hog[s:s + (1 << 28):4096] += 1; time.sleep(0.02)
        time.sleep(0.01)
threading.Thread(target = use, daemon = True).start(); time.sleep(2); low[0] = 1 << 60
r["wrong_short"] = trip(0 if DRY else 16, True); r["low_mib"] = low[0] >> 20; check("at the end")
C["after"][3][700] ^= 5; r["planted_seen"] = len(check("planted")["changed"]) == 1; r["checks"].pop(); r["done"] = True; save(); print(json.dumps({k: v for k, v in r.items() if k != "checks"}), [[c["when"], len(c["changed"])] for c in r["checks"]], flush = True); os._exit(0)
