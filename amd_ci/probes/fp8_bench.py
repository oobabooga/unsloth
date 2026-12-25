"""One decode call of an FP8 layer + LoRA on this Radeon: the old route (its fused GEMV or dequantize + BLAS, then the LoRA) against the one-launch kernel, called directly and replayed from a graph. argv: OUT ; env SHAPES ROWS KINDS"""
import json, os, statistics as S, sys, time, unsloth, torch
from unsloth.kernels import utils as U, gguf_lora_rows_hip as L
L._ENV = "all"; D = torch.bfloat16; res = {"ok": True, "card": torch.cuda.get_device_name(0), "rows": {}}; sync = torch.cuda.synchronize
SH = [tuple(map(int, x.split("-"))) for x in os.environ.get("SHAPES", "1024-1024,3072-1024,1024-3072,2560-9728,9728-2560,4096-4096").split(",")]; MS = [int(m) for m in os.environ.get("ROWS", "1,4,16").split(",")]; CF = [None, (1, 1, 8), (1, 2, 4), (1, 4, 8)]
P0 = {}; U.get_lora_parameters_bias = lambda p: P0["p"]; U._has_active_dora_adapter = lambda p: False; new = U._fp8_lora_linear
@torch.no_grad()
def main():
    for kind in os.environ.get("KINDS", "block,row").split(","):
        for N, K in SH:
            g = torch.Generator("cuda").manual_seed(N + K); W = (torch.randn(N, K, device = "cuda", generator = g) * 8).to(torch.float8_e4m3fn); W_S = (torch.rand((-(N // -128), -(K // -128)) if kind == "block" else (N, 1), device = "cuda", generator = g) * 1e-3 + 1e-3).to(D); W_S.block_size = W.block_size = [128, 128]
            if kind == "row": del W_S.block_size, W.block_size
            layer = torch.nn.Linear(1, 1); A = torch.randn(16, K, device = "cuda", generator = g).to(D); B = (torch.randn(N, 16, device = "cuda", generator = g) * 1e-3).to(D); P0["p"] = (W, W_S, A, B, 1.0, None)
            for M in MS:
                X = torch.randn(M, 1, K, device = "cuda", dtype = D, generator = g)
                def call(k):
                    U._fp8_lora_linear, L._FORCED = ((lambda *a: None), None) if k == "old" else (new, k)
                    return U.fast_linear_forward(layer, X)
                out = {}; ref = call("old").double(); c0 = L.STATS["calls"]
                for k in ["old", *CF]:
                    y = call(k).double(); G = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(G): keep = [call(k) for _ in range(16)]
                    out[k] = {"G": (G, keep), "diff": ((y - ref).norm() / ref.norm()).item(), "e": [], "g": []}
                assert L.STATS["calls"] > c0, "the kernel did not run"
                for rnd in range(5):
                    for k in list(out) if rnd % 2 else list(out)[::-1]:
                        sync(); a = time.perf_counter()
                        for _ in range(40): call(k)
                        sync(); out[k]["e"].append((time.perf_counter() - a) / 40 * 1e6); a = time.perf_counter()
                        for _ in range(4): out[k]["G"][0].replay()
                        sync(); out[k]["g"].append((time.perf_counter() - a) / 64 * 1e6)
                r = {("pick" if k is None else k if k == "old" else "-".join(map(str, k))): (round(S.median(v["e"][1:]), 1), round(S.median(v["g"][1:]), 1), float(f"{v['diff']:.1e}")) for k, v in out.items()}
                res["rows"][f"{kind} {N}x{K} rows {M}"] = r; print("FP8B", kind, f"{N}x{K}", "rows", M, " ".join(f"{k}:{v[0]}/{v[1]}" for k, v in r.items()), "diff", r["pick"][2], flush = True); json.dump(res, open(sys.argv[1], "w"), indent = 1)
main(); print("FP8B done", L.STATS, L._FAILED, flush = True)
