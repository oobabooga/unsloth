"""Does recording and replaying work on this card, and what does one replayed launch cost? argv: OUT"""
import json, statistics as st, sys, time
import unsloth, torch
from unsloth_zoo.temporary_patches.common import torch_compile
D = "cuda"; r = {"ok": False, "torch": torch.__version__, "hip": torch.version.hip, "card": torch.cuda.get_device_properties(0).name, "cases": {}}; torch.manual_seed(0)
norm = torch_compile(lambda x, w: (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim = True) + 1e-6) * w).to(x.dtype))
w, W = torch.rand(2816, device = D), torch.randn(2816, 2816, device = D, dtype = torch.bfloat16) / 53
kinds = {"small PyTorch kernels": lambda x: x * 0.5 + x, "compiled RMSNorm": lambda x: norm(x, w), "matmul": lambda x: x @ W, "sort and gather": lambda x: x.gather(-1, x.argsort(dim = -1, stable = True))}
for k, f in kinds.items():
    for n in (100, 1000):
        def body(x):
            for _ in range(n): x = f(x)
            return x
        c = r["cases"][f"{k} x{n}"] = {}
        try:
            with torch.no_grad():
                x = torch.randn(4, 1, 2816, device = D, dtype = torch.bfloat16); xs = [torch.randn_like(x) for _ in range(3)]; body(x); ref = [body(y).clone() for y in xs]
                def t(fn, m = 7):
                    A, B = [], []
                    for _ in range(m): torch.cuda.synchronize(); s = time.perf_counter(); fn(); a = time.perf_counter(); torch.cuda.synchronize(); A.append(a - s); B.append(time.perf_counter() - s)
                    return round(1e3 * st.median(A), 3), round(1e3 * st.median(B), 3)
                c["eager ms [cpu, whole]"] = t(lambda: body(x)); s = torch.cuda.Stream(); g = torch.cuda.CUDAGraph(); a = time.perf_counter()
                with torch.cuda.stream(s):
                    torch.cuda.synchronize(); g.capture_begin(); o = body(x); g.capture_end()
                c["record ms"] = round(1e3 * (time.perf_counter() - a), 2); same = []
                for y, q in zip(xs, ref): x.copy_(y); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize(); same.append(torch.equal(o, q))
                c["same bits"] = same; c["replay ms [cpu, whole]"] = t(g.replay); del g
        except Exception as e: c["error"] = repr(e)[:400]
        print("GEMM HIPGRAPH", k, n, c, flush = True); json.dump(r, open(sys.argv[1], "w"), indent = 1)
r["ok"] = all("error" not in c for c in r["cases"].values()); json.dump(r, open(sys.argv[1], "w"), indent = 1)
