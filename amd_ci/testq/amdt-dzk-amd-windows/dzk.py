"""Radeon: the loss gradient dz[rows, vocab] @ head[vocab, hidden] in bf16: rocBLAS as today, turned, and one Triton kernel (tile sweep). dzk.py [OUT.json]"""
import json, os, statistics as st, sys, time
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["TESTQ_OUT"], "dzk.json"); os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
QUICK = os.environ.get("QUICK", "0") == "1"
import torch, triton, triton.language as tl
import unsloth_zoo.rocm_blas  # the BLAS library a run gets
D = torch.device("cuda", 0); bf = torch.bfloat16; res = []
@triton.jit
def dzk(X, W, OUT, M, N, K, sx, sw, so, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM); n = tl.program_id(1) * BN + tl.arange(0, BN); mm = m < M; mn = n < N
    acc = tl.zeros((BM, BN), dtype = tl.float32); x = X + m.to(tl.int64)[:, None] * sx
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK); mk = k < K
        a = tl.load(x + k[None, :], mask = mm[:, None] & mk[None, :], other = 0.0)
        w = tl.load(W + k.to(tl.int64)[:, None] * sw + n[None, :], mask = mk[:, None] & mn[None, :], other = 0.0)
        acc = tl.dot(a, w, acc)
    tl.store(OUT + m.to(tl.int64)[:, None] * so + n[None, :], acc, mask = mm[:, None] & mn[None, :])
def kern(dz, w, t):
    M, K = dz.shape; N = w.shape[1]; out = torch.empty((M, N), device = D); bm, bn, bk, nw = t
    dzk[(triton.cdiv(M, bm), triton.cdiv(N, bn))](dz, w, out, M, N, K, dz.stride(0), w.stride(0), N, BM = bm, BN = bn, BK = bk, num_warps = nw, num_stages = 1); return out
def once(fn, k = 2):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(k): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / k * 1e3
def one(dz, w): return (dz @ w).float()
def turned(dz, w): return (w.t() @ dz.t()).t().float()
TL = [(64, 64, 64, 4), (64, 64, 32, 4), (32, 64, 64, 4), (64, 128, 32, 8), (32, 128, 32, 4), (32, 128, 64, 4), (64, 32, 64, 4), (128, 64, 32, 8), (128, 64, 64, 8), (64, 128, 64, 8), (32, 64, 32, 4), (64, 64, 64, 8), (128, 128, 32, 8), (128, 32, 64, 4)]
P = torch.cuda.get_device_properties(0); print("CARD", P.name, P.gcnArchName, torch.__version__, torch.backends.cuda.preferred_blas_library(), flush = True)
free = torch.cuda.mem_get_info()[0] / 2 ** 30
S = [(128256, 4096), (151936, 4096), (128256, 2048), (128256, 3072), (151936, 2560), (151936, 2048), (32768, 4096), (262144, 2560), (262144, 2816), (262144, 1536), (248320, 2560), (128256, 8192), (201088, 2880), (151936, 1024), (151936, 5120), (100352, 4096)]
if QUICK: S = S[:9]
best = {}
for V, H in S:
    if V * H * 2 / 2 ** 30 > free - 3: print("SKIP", V, H, "memory"); continue
    w = torch.randn(V, H, device = D, dtype = bf) * 0.05
    for n in (64, 128, 256, 512, 1024, 2048):
        try:
            dz = torch.empty(n, V, device = D, dtype = bf)
            for a in range(0, n, 128): dz[a:a + 128] = torch.randn(min(128, n - a), V, device = D) * torch.rand(min(128, n - a), V, device = D).pow_(8)
        except torch.OutOfMemoryError: print("OOM", V, H, n); torch.cuda.empty_cache(); continue
        exact = torch.zeros(n, H, device = D, dtype = torch.float64)
        for a in range(0, V, 16384): exact += dz[:, a:a + 16384].double() @ w[a:a + 16384].double()
        F = {"one": one, "turned": turned}
        tl_ = TL if (V, H) in S[:3] and n in (128, 512, 2048) or not best else [t for t in dict.fromkeys(best.values())][:6]
        for t in tl_: F[str(t)] = lambda dz, w, t = t: kern(dz, w, t)
        err, T = {}, {}
        for k, f in list(F.items()):
            try: f(dz, w); err[k] = float((f(dz, w).double() - exact).norm() / exact.norm()); T[k] = []
            except Exception as e: print("FAILED", k, str(e)[:100], flush = True); del F[k]
        for order in (list(F), list(F)[::-1]) * 2:
            for k in order: T[k].append(once(lambda: F[k](dz, w)))
        x = torch.randn(n, H, device = D, dtype = bf); fw = min(once(lambda: x @ w.t()) for _ in range(3)); ms = {k: round(st.median(v), 3) for k, v in T.items()}
        b = min((v, k) for k, v in ms.items() if k[0] == "("); best[n if (V, H) in S[:3] else 0] = eval(b[1]) if (V, H) in S[:3] else best.get(0, eval(b[1]))
        r = dict(V = V, H = H, rows = n, forward = round(fw, 3), ms = ms, spread = {k: round(max(v) / min(v), 3) for k, v in T.items()}, err = {k: f"{v:.2e}" for k, v in err.items()}); res.append(r); json.dump(res, open(OUT, "w"))
        print("DZK", V, H, n, "forward", r["forward"], "one", ms["one"], err["one"].__format__(".2e"), "turned", ms["turned"], "kernel", b[1], b[0], err[b[1]].__format__(".2e"), "| kernel/one", round(b[0] / ms["one"], 3), flush = True)
        del dz, x, exact
    del w; torch.cuda.empty_cache()
