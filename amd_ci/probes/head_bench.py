"""The 16-bit output head for one token on this Radeon: torch.mv (today for 1 answer), F.linear, the same with the row doubled, one-launch kernel; rocBLAS and hipBLASLt; called directly and from a graph. argv: OUT ; env SHAPES"""
import json, os, statistics as S, sys, time, unsloth, torch
from unsloth.kernels import rocm_skinny_linear as K1
F = torch.nn.functional; D = torch.bfloat16; res = {"ok": True, "card": torch.cuda.get_device_name(0), "rows": {}}; sync = torch.cuda.synchronize
SH = [tuple(map(int, x.split("-"))) for x in os.environ.get("SHAPES", "151936-1024,128256-2048,151936-2560,262144-1152,262144-2304").split(",")]
def backend(n): torch.backends.cuda.preferred_blas_library(n)
@torch.no_grad()
def main():
    for N, K in SH:
        g = torch.Generator("cuda").manual_seed(N + K); W = torch.randn(N, K, device = "cuda", generator = g).to(D); x = torch.randn(1, K, device = "cuda", generator = g).to(D); x4 = x.repeat(4, 1); want = x.float() @ W.float().t()
        def two():
            return F.linear(x.expand(2, K).contiguous(), W)[:1]
        m = {"mv": lambda: torch.mv(W, x[0])[None], "linear1": lambda: F.linear(x, W), "doubled": two, "linear4": lambda: F.linear(x4, W)[:1]}
        for c in (None, (16, 128, 4, 1, 2), (32, 128, 4, 1, 2), (32, 64, 8, 1, 2), (64, 64, 8, 1, 2), (16, 256, 2, 1, 2)): m["one" if c is None else "one_" + "-".join(map(str, c))] = lambda c = c: K1.skinny_linear(x, W, None, None, 1.0, **({} if c is None else {"config": c}))
        out = {}
        for lib in ("cublas", "cublaslt"):
            backend(lib)
            for k, f in m.items():
                if lib == "cublaslt" and k.startswith("one"): continue
                try:
                    y = f().float(); G = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(G): keep = [f() for _ in range(4)]
                    e, r = [], []
                    for _ in range(5):
                        sync(); a = time.perf_counter(); [f() for _ in range(10)]; sync(); e.append((time.perf_counter() - a) / 10 * 1e6)
                        a = time.perf_counter(); [G.replay() for _ in range(3)]; sync(); r.append((time.perf_counter() - a) / 12 * 1e6)
                    out[f"{lib}:{k}"] = (round(S.median(e[1:])), round(S.median(r[1:])), float(f"{((y - want).norm() / want.norm()).item():.1e}"))
                except Exception as err: out[f"{lib}:{k}"] = str(err)[:120]
        res["rows"][f"{N}x{K}"] = out; print("HEAD", f"{N}x{K}", out, flush = True); json.dump(res, open(sys.argv[1], "w"), indent = 1)
main()
