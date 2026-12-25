"""Plain PyTorch, nothing of Unsloth and no Triton: is one large bfloat16 matmul always the same after a short pause? argv: OUT SECONDS [CASE,..]
Cases run in turns (500 rounds each, again and again until the time is over). A round: 5 ms sleep, then three times C = A @ B. Every C is compared on the card with the most common result of the first nine."""
import collections, json, sys, time, torch
out, secs = sys.argv[1], float(sys.argv[2]); only = sys.argv[3].split(",") if len(sys.argv) > 3 else None; dev = sys.argv[4] if len(sys.argv) > 4 else "cuda"; big = dev == "cuda"; K0, M, N = (151936, 512, 1024) if big else (1000, 64, 32); step = 500 if big else 5
g = torch.Generator(dev).manual_seed(1); A = torch.randn(M, K0, device = dev, generator = g) * 1e-6; B = torch.randn(K0, N, device = dev, generator = g) * 0.02; sync = torch.cuda.synchronize if big else (lambda: None); T = {}
def ab(dt):
    if dt not in T: T[dt] = (A.to(dt), B.to(dt)) if dt != torch.float16 else ((A * 1e3).to(dt), B.to(dt))
    return T[dt]
def lib(n):
    if big: torch.backends.cuda.preferred_blas_library(n)
bf, half, full = torch.bfloat16, torch.float16, torch.float32
def split(k):   # the long side in pieces of k
    def f(): a, b = ab(bf); c = torch.zeros(M, N, device = dev); [c.add_(a[:, i:i + k] @ b[i:i + k]) for i in range(0, K0, k)]; return c
    return f
one = lambda dt: (lambda: ab(dt)[0] @ ab(dt)[1])
R, L = "cublas", "cublaslt"   # PyTorch's names for rocBLAS and hipBLASLt on Radeon
cases = {"rocblas": (R, one(bf), .005), "hipblaslt": (L, one(bf), .005), "default": ("default", one(bf), .005), "rocblas_nopause": (R, one(bf), 0), "rocblas_split16k": (R, split(16384), .005), "rocblas_split4k": (R, split(4096), .005), "rocblas_fp16": (R, one(half), .005), "rocblas_fp32": (R, one(full), .005), "hipblaslt_split16k": (L, split(16384), .005)}
cases = {k: v for k, v in cases.items() if not only or k in only}; res = {"ok": False, "torch": torch.__version__, "rounds": collections.Counter(), "wrong": collections.Counter(), "events": [], "ms": {}, "shape": [M, K0, N]}; ref = {}
if big: print("GEMM default library", torch.backends.cuda.preferred_blas_library(), torch.cuda.get_device_properties(0).gcnArchName, flush = True)
for k, (l, f, _) in cases.items():
    lib(l); r = [f() for _ in range(9)]; ref[k] = max(r, key = lambda t: sum(torch.equal(t, u) for u in r)).clone(); print("GEMM", k, "equal of the first nine:", sum(torch.equal(ref[k], u) for u in r), flush = True)
t0 = time.time(); turn = 0
while time.time() - t0 < secs:
    for k, (l, f, nap) in cases.items():
        lib(l); r = ref[k]; t = time.time()
        for i in range(step):
            if nap: sync(); time.sleep(nap)
            cs = [f() for _ in range(3)]; fl = torch.stack([(c != r).any() for c in cs]).tolist()
            for j, z in enumerate(fl):
                if z:
                    c = cs[j]; d = c != r; w = d.nonzero(); res["wrong"][k] += 1
                    if sum(e["case"] == k for e in res["events"]) < 25: res["events"].append({"case": k, "turn": turn, "round": i, "which": j, "elements": len(w), "rows": sorted(set(w[:, 0].tolist()))[:40], "cols": sorted(set(w[:, 1].tolist()))[:40], "got": c[d][:4].double().tolist(), "right": r[d][:4].double().tolist(), "again_equal": bool(torch.equal(c, cs[j]))})
        res["rounds"][k] += step; res["ms"][k] = round((time.time() - t) / step * 1e3, 2)
    turn += 1; json.dump(res, open(out, "w"), indent = 1)
res["ok"] = True; json.dump(res, open(out, "w"), indent = 1)
for k in cases: print("GEMM", k, "wrong", res["wrong"][k], "of", 3 * res["rounds"][k], "products in", res["rounds"][k], "rounds,", res["ms"][k], "ms a round", flush = True)
for e in res["events"][:12]: print("   ", json.dumps(e)[:420], flush = True)
