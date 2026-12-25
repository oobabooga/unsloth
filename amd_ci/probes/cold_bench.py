"""16-bit layer + LoRA for a few rows as in a real model: every call takes another weight (256 MB of them in a ring), so that none is still in the chip's cache. rocBLAS and hipBLASLt against the one-launch kernel and its settings, plus the share of a 0.02% LoRA each keeps. argv: OUT ; env SHAPES ROWS CONFIGS"""
import json, os, statistics as S, sys, time, unsloth, torch
from unsloth.kernels import utils as U, rocm_skinny_linear as K1
D = torch.bfloat16; res = {"ok": True, "card": torch.cuda.get_device_name(0), "rows": {}}; sync = torch.cuda.synchronize; lib = torch.backends.cuda.preferred_blas_library; start = lib()
T = lambda n, d, c: [tuple(map(int, x.split(c))) for x in os.environ.get(n, d).split(",")]
SH = T("SHAPES", "2048x1024,3072x1024,1024x3072,1024x2560,4096x2560,2560x4096,9728x2560,2560x9728,4096x4096,14336x4096,4096x14336", "x"); MS = [m[0] for m in T("ROWS", "1,4,8", "-")]
CF = T("CONFIGS", "64-64-2-1-2,64-64-2-2-2,64-64-2-4-2,64-64-2-8-2,64-128-4-1-2,32-128-4-1-2,16-256-2-1-2", "-"); gate = U._rocm_skinny_supported; P = {}; layer = torch.nn.Linear(1, 1); U.get_lora_parameters_bias = lambda p: P["p"]; U._has_active_dora_adapter = lambda p: False
MAIN = K1.pick_config
@torch.no_grad()
def main():
    for N, K in SH:
        g = torch.Generator("cuda").manual_seed(N + K); n = max(3, -(-256 * 2**20 // (2 * N * K))); W0 = (torch.randn(N, K, device = "cuda", generator = g) * 0.02).to(D); ring = [W0] + [W0.clone() for _ in range(n - 1)]
        A = torch.randn(16, K, device = "cuda", generator = g).to(D); B = (torch.randn(N, 16, device = "cuda", generator = g) * 1e-6).to(D); Z = B * 0
        for M in MS:
            X = torch.randn(M, 1, K, device = "cuda", dtype = D, generator = g); x = (X[:, 0].double() @ A.double().t()) @ B.double().t(); want = X[:, 0].double() @ W0.double().t() + x; base = K1.pick_config(N, K)
            def call(k, w = W0, b = B):
                if type(k) is str:
                    U._rocm_skinny_supported = lambda d: False; P["p"] = (w, None, A, b, 1.0, None)
                    try: return U.fast_linear_forward(layer, X)[:, 0]
                    finally: U._rocm_skinny_supported = gate
                return K1.skinny_linear(X[:, 0], w, A, b, 1.0, None, k)
            out = {}
            for k in ["cublas", "cublaslt", base, *[c for c in CF if c != base]]:
                lib(k if type(k) is str else "cublas")
                try: y = call(k).double()
                except Exception as e: print("COLD refused", k, str(e)[:120], flush = True); continue
                share = (((y - call(k, W0, Z).double()) * x).sum() / (x * x).sum()).item(); G = torch.cuda.CUDAGraph()
                with torch.cuda.graph(G): keep = [call(k, w) for w in ring]
                out[k] = {"G": (G, keep), "t": [], "hot": [], "share": round(share, 2), "err": float(f"{((y - want).norm() / want.norm()).item():.1e}")}
            for rnd in range(7):
                for k in list(out) if rnd % 2 else list(out)[::-1]:
                    r = out[k]; sync(); a = time.perf_counter(); r["G"][0].replay(); r["G"][0].replay(); sync(); r["t"].append((time.perf_counter() - a) / 2 / n * 1e6)
                    lib(k if type(k) is str else "cublas"); sync(); a = time.perf_counter(); [call(k) for _ in range(20)]; sync(); r["hot"].append((time.perf_counter() - a) / 20 * 1e6)
            r = {({"cublas": "rocblas", "cublaslt": "hipblaslt"}[k] if type(k) is str else ("pick " if k == base else "") + "-".join(map(str, k))): (round(S.median(v["t"][1:]), 1), round(S.median(v["hot"][1:]), 1), v["share"], v["err"]) for k, v in out.items()}
            res["rows"][f"{N}x{K} rows {M}"] = r; print("COLD", f"{N}x{K}", "rows", M, "routed", K1.routed(N, K), " ".join(f"{k}:{v[0]}/{v[1]}/{v[2]}" for k, v in r.items()), flush = True); json.dump(res, open(sys.argv[1], "w"), indent = 1); del out
        del ring; torch.cuda.empty_cache()
main(); lib(start); print("COLD done", flush = True)
