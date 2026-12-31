# per-expert dW kernel with the vector row range (the form ROCm avoids today) and the scalar one, all tiles, against float64
import os, torch, unsloth
from unsloth.kernels.moe.grouped_gemm import interface as gi
real = gi.is_rocm_torch
def routing(E, T, kind, g):
    if kind == "edges": m = torch.tensor([0, 1, 63, 64, 65, 127, 128, 129, 2, 0, 31, 33, 255, 257, 1, 0][:E]); m[E // 2] += T - int(m.sum())
    elif kind == "last": m = torch.zeros(E, dtype = torch.int64); m[-1] = T
    elif kind == "even": m = torch.full((E,), T // E)
    else: m = torch.bincount(torch.randint(0, E, (T,), generator = g), minlength = E)
    return m.to("cuda", torch.int32)
E, topk = 16, 4
for form in ("scalar", "vector"):
    gi.is_rocm_torch = real if form == "scalar" else (lambda m = None: False)
    for dt in (torch.bfloat16, torch.float16):
        for warps in (8, 4):
            for stages in (1, 2, 3):
                n = bad = 0; worst = 0.0
                for (N, K, T) in ((256, 512, 512), (512, 256, 512), (1536, 2048, 512)):
                    for tile in ((64, 64, 64), (64, 64, 128), (128, 64, 64), (128, 64, 128)):
                        for px in (True, False):
                            for kind in ("edges", "last", "even", "random"):
                                g = torch.Generator("cuda").manual_seed(n); X = torch.randn(T if px else T * topk, K, device = "cuda", generator = g).to(dt); dY = torch.randn(T * topk, N, device = "cuda", generator = g).to(dt) / 64
                                m = routing(E, T * topk, kind, torch.Generator().manual_seed(n)); ga = torch.randperm(T * topk, device = "cuda", generator = g).to(torch.int32)
                                try: o = gi._grouped_gemm_dW_impl(X, dY, m, ga, topk, BLOCK_SIZE_M = tile[0], BLOCK_SIZE_N = tile[1], BLOCK_SIZE_K = tile[2], num_warps = warps, num_stages = stages, permute_x = px, permute_y = not px)
                                except gi.OutOfResources: continue
                                torch.cuda.synchronize(); r = torch.zeros(E, N, K, dtype = torch.float32, device = "cuda"); s = 0
                                for e, c in enumerate(m.tolist()): rows = torch.arange(s, s + c, device = "cuda"); r[e] = dY[rows if px else ga[rows].long()].float().T @ X[ga[rows].long() // topk if px else rows].float(); s += c
                                d = float((o.float() - r).norm() / r.norm()); n += 1; bad += not d < 1e-2; worst = max(worst, d if d == d else float("inf"))
                print("DW", form, str(dt)[6:], "warps", warps, "stages", stages, "wrong", bad, "of", n, "worst", f"{worst:.2e}", flush = True)
