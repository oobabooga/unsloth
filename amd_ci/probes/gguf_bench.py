"""One decode call of a packed GGUF layer + LoRA on this Radeon: the old route against the one-launch kernel and its settings, run directly and replayed from a graph. argv: OUT ; env SHAPES TYPES CONFIGS ROWS"""
import json, os, statistics as S, sys, time, types, unsloth, torch
from unsloth.kernels import utils as U, gguf_lora_rows_hip as L, rocm_skinny_linear as K1
from unsloth.models import gguf_packed as P
from unsloth_zoo.gguf_kernels.testing import random_packed
from unsloth_zoo.gguf_kernels.reference import dequantize_reference
L._ENV = "all"; D = torch.bfloat16; res = {"ok": True, "card": torch.cuda.get_device_name(0), "rows": {}}; E = lambda n, d: [tuple(map(int, x.split("-"))) for x in os.environ.get(n, d).split(",")]
SH = E("SHAPES", "1024-1024,3072-1024,1024-3072,2560-2560,9728-2560,2560-9728,4096-4096"); TY = [t[0] for t in E("TYPES", "12,14")]; CF = E("CONFIGS", "1-2-8,1-2-4,1-1-8,1-4-8,1-1-4"); MS = [m[0] for m in E("ROWS", "1,4,16")]
U.get_lora_parameters_bias = lambda p: P0["p"]; U._has_active_dora_adapter = lambda p: False; P0 = {}; new = U._gguf_lora_linear; sync = torch.cuda.synchronize
@torch.no_grad()
def main():
    for t in TY:
        for N, K in SH:
            packed = random_packed(t, N, K, seed = 1, special = False).cuda(); layer = P.UnslothGGUFLinear.from_packed(packed, t, K, N); g = torch.Generator("cuda").manual_seed(N + K)
            A = torch.randn(16, K, device = "cuda", generator = g).to(D); B = (torch.randn(N, 16, device = "cuda", generator = g) * 1e-3).to(D); dense = layer.dequantize_weight(D); P0["p"] = (layer.weight_packed, layer.mxfp4_quant_state(), A, B, 1.0, None)
            ring = [layer] + [P.UnslothGGUFLinear.from_packed(packed.clone(), t, K, N) for _ in range(-(-256 * 2**20 // packed.numel()) if os.environ.get("COLD") else 0)]; PS = [(l.weight_packed, l.mxfp4_quant_state(), A, B, 1.0, None) for l in ring]
            for M in MS:
                X = torch.randn(M, 1, K, device = "cuda", dtype = D, generator = g)
                def call(k, i = 0):
                    P0["p"] = PS[i]
                    if k == "dense16": return K1.skinny_linear(X[:, 0], dense, A, B, 1.0)[:, None]   # the weight unpacked once and kept
                    U._gguf_lora_linear, L._FORCED = (None, None) if k == "old" else (new, None if k == "pick" else k)
                    return U.fast_linear_forward(ring[i], X)
                names = ["old", *(["dense16"] if M <= 16 else []), "pick", *CF]; out = {}; ref = call("old").double()
                for k in names:
                    y = call(k).double(); G = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(G): keep = [call(k, i % len(ring)) for i in range(max(16, len(ring)))]
                    out[k] = {"G": (G, keep), "diff": ((y - ref).norm() / ref.norm()).item(), "e": [], "g": []}
                for rnd in range(5):
                    for k in names if rnd % 2 else names[::-1]:
                        sync(); a = time.perf_counter()
                        for _ in range(40): call(k)
                        sync(); out[k]["e"].append((time.perf_counter() - a) / 40 * 1e6); a = time.perf_counter()
                        for _ in range(4): out[k]["G"][0].replay()
                        sync(); out[k]["g"].append((time.perf_counter() - a) / 4 / max(16, len(ring)) * 1e6)
                r = {"-".join(map(str, k)) if type(k) is tuple else k: (round(S.median(v["e"][1:]), 1), round(S.median(v["g"][1:]), 1), float(f"{v['diff']:.1e}")) for k, v in out.items()}
                res["rows"][f"{t} {N}x{K} rows {M}"] = r; print("GGUFB", t, f"{N}x{K}", "rows", M, " ".join(f"{k}:{v[0]}/{v[1]}" for k, v in r.items()), "diff", r["pick"][2], flush = True); json.dump(res, open(sys.argv[1], "w"), indent = 1)
main(); print("GGUFB done", L.STATS, L._FAILED, flush = True)
