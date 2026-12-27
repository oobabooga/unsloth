"""Radeon: product + addend in one rounding against the product alone, ways to call it. x [M,K] @ W^T [N,K] + D, bf16"""
import itertools, json, os, statistics as st, sys, time
import torch, unsloth_zoo
C = torch.cuda; bf = torch.bfloat16; res = []; LIMIT = float(os.environ.get("LIMIT_S", 500)); T0 = time.time()
print("AV", C.get_device_name(), torch.__version__, "ADDMM_HIP_LT off:", os.environ.get("DISABLE_ADDMM_HIP_LT"), flush = True)
SZ = [(2560, 2048), (2560, 10240), (10240, 2560), (4096, 4096), (2048, 4096), (3072, 9216), (9216, 3072), (4096, 14336), (14336, 4096), (2048, 2048), (4096, 1024), (4096, 2048)]
def ch(n):
    def f(x, W, D):
        for a in range(0, x.shape[0], n): D[a:a + n].addmm_(x[a:a + n], W.t())
        return D
    return f
def rows2(x, W, D): m = x.shape[0] // 2; D[:m].addmm_(x[:m], W.t()); D[m:].addmm_(x[m:], W.t()); return D
def cols2(x, W, D): n = W.shape[0] // 2; torch.addmm(D[:, :n], x, W[:n].t(), out = D[:, :n]); torch.addmm(D[:, n:], x, W[n:].t(), out = D[:, n:]); return D
V = {"mm": lambda x, W, D: x @ W.t(), "mm+": lambda x, W, D: (x @ W.t()).add_(D), "addmm_": lambda x, W, D: D.addmm_(x, W.t()), "addmm": lambda x, W, D: torch.addmm(D, x, W.t()), "tr": lambda x, W, D: torch.addmm(D.t(), W, x.t()).t(), "rows2": rows2, "c512": ch(512), "c1024": ch(1024), "cols2": cols2, "badd": lambda x, W, D: torch.baddbmm(D[None], x[None], W.t()[None])[0]}
with torch.no_grad():
    for K, N in SZ:
        W = (torch.randn(N, K, device = "cuda") * .02).to(bf)
        for M in (512, 1024, 2048, 4096):
            if time.time() - T0 > LIMIT: break
            x = torch.randn(M, K, device = "cuda", dtype = bf); D = (torch.randn(M, N, device = "cuda") * 1e-3).to(bf); R = {k: [] for k in V if not (k == "c512" and M <= 512 or k == "c1024" and M <= 1024)}; R["mm"] = []
            n = max(2, min(20, int(8e-3 / max(1e-5, M * K * N / 2e13))))
            for r in range(5):
                for k in (list(R) if r % 2 else list(R)[::-1]):
                    f = V[k]; f(x, W, D); C.synchronize(); s = time.perf_counter()
                    for _ in range(n): f(x, W, D)
                    C.synchronize(); R[k].append((time.perf_counter() - s) / n * 1e6)
                D.normal_(std = 1e-3)
            m = {k: round(st.median(v), 1) for k, v in R.items()}; best = min((k for k in m if k not in ("mm", "mm+")), key = m.get); res.append((K, N, M, m)); print("AV", K, N, M, "addmm_/mm", round(m["addmm_"] / m["mm"], 2), "mm+/mm", round(m["mm+"] / m["mm"], 2), "best", best, round(m[best] / m["mm"], 2), {k: round(v / m["mm"], 2) for k, v in m.items()}, flush = True)
if len(sys.argv) > 1: json.dump(res, open(sys.argv[1], "w"))
