"""Which 16-bit products of AMD's matrix library read past the end of an input. Every input ends exactly where its memory block ends; a child runs the
cases one by one, a fault ends the child, the next one goes on behind it. oobv.py OUT.json [layers|lora|odd|all]"""
import json, os, re, sys
os.environ.setdefault("HIP_LAUNCH_BLOCKING", "1"); os.environ.setdefault("AMD_SERIALIZE_KERNEL", "3")
import torch
OUT, WHAT = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "all"); MB2 = 2 << 20
LAYERS = [(4096, 4096), (4096, 1024), (4096, 14336), (14336, 4096), (2560, 2560), (2560, 512), (2560, 9728), (9728, 2560), (1536, 6144), (6144, 1536), (2816, 1408), (1408, 2816), (1152, 6912), (4096, 12288), (12288, 4096), (3584, 512)]
LORA = [(k, r) for k in (4096, 2560, 2816, 1536, 5760) for r in (8, 16, 96)] + [(r, n) for n in (4096, 2560, 14336, 5760, 1024) for r in (8, 16, 96)]
ODD = [(4096, 32001), (2560, 50257), (4096, 2), (4096, 8), (2560, 8), (1000, 4096), (4096, 1000), (700, 700), (4095, 4097), (2560, 100), (768, 300)]
ROWS = [1, 13, 377, 1001, 2047]; C = []
for name, L in (("layers", LAYERS), ("lora", LORA), ("odd", ODD)):
    if WHAT in (name, "all"): C += [(name, f, K, N, M, d) for d in ("bfloat16", "float16") for K, N in L for M in (ROWS if d == "bfloat16" else [377]) for f in ("fwd", "fwdt", "dx", "dw")]
def child(at):
    keep = []
    def end(*s):
        n = dt.itemsize
        for v in s: n *= v
        size = max(10 << 20, -(-n // MB2) * MB2); q = torch.empty(size, dtype = torch.uint8, device = "cuda"); keep.append(q); return q[size - n:].view(dt).view(*s).fill_(.01)
    for i in range(at, len(C)):
        name, f, K, N, M, d = C[i]; dt = getattr(torch, d); keep.clear(); torch.cuda.empty_cache()
        if f == "fwd": a, b = end(M, K), end(N, K); g = lambda: a @ b.t()
        if f == "fwdt": a, b = end(M, K), end(K, N); g = lambda: a @ b
        if f == "dx": a, b = end(M, N), end(N, K); g = lambda: a @ b
        if f == "dw": a, b = end(M, N), end(M, K); g = lambda: a.t() @ b
        torch.cuda.synchronize(); print("CASE", i, hex(a.data_ptr() + a.numel() * dt.itemsize), hex(b.data_ptr() + b.numel() * dt.itemsize), flush = True); y = g(); torch.cuda.synchronize(); print("OK", i, flush = True); del y, a, b, g
at = 0; bad = []; done = 0
while at < len(C):
    r, w = os.pipe(); pid = os.fork()
    if pid == 0: os.dup2(w, 1); os.dup2(w, 2); os.close(r); child(at); os._exit(0)
    os.close(w); t = os.fdopen(r, errors = "replace").read(); os.waitpid(pid, 0); last = [l.split() for l in t.splitlines() if l.startswith("CASE ")]; ok = {int(l.split()[1]) for l in t.splitlines() if l.startswith("OK ")}; done += len(ok)
    if not last: print("CHILD FAILED", t[-600:]); break
    i = int(last[-1][1])
    if i in ok: at = i + 1; continue
    m = re.search(r"faulting addr: (0x[0-9a-f]+), kernel: (\S+)", t); addr = int(m[1], 16) if m else None; ker = m[2] if m else t[-160:].replace("\n", " ")
    past = None if addr is None else [addr - int(e, 16) for e in last[-1][2:4]]; short = re.sub(r"_SN_.*", "", ker); who = None if past is None else ("first" if abs(past[0]) < 1 << 16 else "second" if abs(past[1]) < 1 << 16 else "elsewhere")
    bad.append(dict(case = C[i], kernel = ker, reads = who, past = past)); print("FAULT", *C[i], "input", who, short, flush = True); at = i + 1; json.dump(bad, open(OUT, "w"))
p = torch.cuda; print("OOBV", p.get_device_name(), torch.__version__, torch.version.hip, "cases", len(C), "passed", done, "faults", len(bad), flush = True); json.dump(bad, open(OUT, "w"))
