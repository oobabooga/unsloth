"""One decode call of a 16-bit layer + LoRA on this card: today's route (BLAS) against the one-launch kernel and its settings, run directly and replayed from a graph.
Also the share of a 0.02% LoRA that survives. argv: OUT"""
import json, os, statistics as S, sys, time, unsloth, torch
from unsloth.kernels import utils as U, rocm_skinny_linear as K1
CPU = not torch.cuda.is_available(); dev = "cpu" if CPU else "cuda"; D = torch.bfloat16; res = {"ok": True, "rows": {}, "card": None if CPU else torch.cuda.get_device_name(0)}
SH = [(1024, 1024), (2048, 1024), (3072, 1024), (1024, 3072), (2048, 2048), (8192, 2048), (2560, 2560), (9728, 2560), (2560, 9728), (4096, 2560), (2560, 4096), (4096, 4096), (1024, 4096), (14336, 4096), (4096, 14336), (3840, 3840), (15360, 3840)]
if os.environ.get("SHAPES"): SH = [tuple(map(int, x.split("x"))) for x in os.environ["SHAPES"].split(",")]
CF = [tuple(map(int, x.split("-"))) for x in os.environ["CONFIGS"].split(",")] if os.environ.get("CONFIGS") else [(64, 64, 2, 1, 2), (64, 64, 2, 4, 2), (64, 64, 2, 8, 2), (64, 128, 4, 4, 2), (128, 64, 4, 4, 2), (32, 64, 2, 4, 2)]
sync = (lambda: None) if CPU else torch.cuda.synchronize; P = {}; U.get_lora_parameters_bias = lambda p: P["p"]; U._has_active_dora_adapter = lambda p: False; gate = U._rocm_skinny_supported if hasattr(U, "_rocm_skinny_supported") else None
layer = torch.nn.Linear(1, 1)


def blas(X):
    U._rocm_skinny_supported = lambda d: False
    try: return U.fast_linear_forward(layer, X[:, None])[:, 0]
    finally: U._rocm_skinny_supported = gate


@torch.no_grad()
def main():
    for N, K in SH[:2] if CPU else SH:
        g = torch.Generator(dev).manual_seed(N + K); W = (torch.randn(N, K, device = dev, generator = g) * 0.02).to(D); R = 16
        A = torch.randn(R, K, device = dev, generator = g).to(D); B = (torch.randn(N, R, device = dev, generator = g) * 2e-4 * 0.02 / 4).to(D); Z = B * 0
        for M in (1, 4, 8, 16):
            X = torch.randn(M, K, device = dev, dtype = D, generator = g); base = K1.pick_config(N, K); cfg = [base] + [c for c in CF if c != base]
            def call(k, b):
                P["p"] = (W, None, A, b, 1.0, None); return blas(X) if k == "blas" else K1.skinny_linear(X, W, A, b, 1.0, None, cfg[k])
            F = ["blas"] + ([] if CPU else list(range(len(cfg)))); out = {}
            x = (X.double() @ A.double().t()) @ B.double().t(); want = X.double() @ W.double().t() + x
            for k in F:
                y = call(k, B).double(); n = ("blas" if k == "blas" else "pick " if k == 0 else "") + ("" if k == "blas" else ",".join(map(str, cfg[k]))); r = out[n] = {"err": ((y - want).norm() / want.norm()).item(), "share": round((((y - call(k, Z).double()) * x).sum() / (x * x).sum()).item(), 3)}
                if CPU: continue
                G = torch.cuda.CUDAGraph()
                with torch.cuda.graph(G): keep = [call(k, B) for _ in range(16)]
                r["G"] = (G, keep, k)
            if not CPU:
                t = {n: ([], []) for n in out}
                for rnd in range(6):
                    for n in (list(out) if rnd % 2 else list(out)[::-1]):
                        G, _, k = out[n]["G"]; sync(); a = time.perf_counter()
                        for _ in range(60): call(k, B)
                        sync(); t[n][0].append((time.perf_counter() - a) / 60 * 1e6); a = time.perf_counter()
                        for _ in range(5): G.replay()
                        sync(); t[n][1].append((time.perf_counter() - a) / 80 * 1e6)
                for n in out: out[n].pop("G"); out[n]["eager_us"], out[n]["graph_us"] = (round(S.median(v[1:]), 1) for v in t[n])
            res["rows"][f"{N}x{K} rows {M}"] = out; print("SKINNY", f"{N}x{K}", "rows", M, "routed", K1.routed(N, K), "  ".join(f"{n}: {v.get('eager_us')}/{v.get('graph_us')} share {v['share']} err {v['err']:.1e}" for n, v in out.items()), flush = True); json.dump(res, open(sys.argv[1], "w"), indent = 1)


main(); print("SKINNY done", flush = True)
