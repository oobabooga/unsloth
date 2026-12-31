# expert gradient kernel: the fallback tile with 8 warps (wrong before the repair, 4 is used on ROCm today) against 4: right against float32, and time
import torch, time, statistics as st, unsloth
from unsloth.kernels.moe.grouped_gemm import interface as gi
sync = torch.cuda.synchronize
def routing(E, T): g = torch.Generator().manual_seed(0); w = torch.exp(0.55 * torch.randn(E, generator = g)); return torch.bincount(torch.multinomial(w, T, replacement = True, generator = g), minlength = E).to("cuda", torch.int32)
for name, E, N, K, T, topk in (("Qwen3-30B-A3B down", 128, 2048, 768, 2048, 8), ("Qwen3-30B-A3B gate+up", 128, 1536, 2048, 2048, 8), ("gpt-oss-20b gate+up", 32, 5760, 2880, 2048, 4)):
    X = torch.randn(T, K, device = "cuda", dtype = torch.bfloat16); dY = torch.randn(T * topk, N, device = "cuda", dtype = torch.bfloat16) / 64; m = routing(E, T * topk); ga = torch.randperm(T * topk, device = "cuda").to(torch.int32)
    r = torch.zeros(E, N, K, device = "cuda"); s = 0
    for e, c in enumerate(m.tolist()): i = ga[s:s + c].long(); r[e] = dY[s:s + c].float().T @ X[i // topk].float(); s += c
    for tile in ((64, 128, 64), (64, 128, 128), (64, 64, 256)):
        def go(w): return gi._grouped_gemm_dW_impl(X, dY, m, ga, topk, BLOCK_SIZE_M = tile[0], BLOCK_SIZE_N = tile[1], BLOCK_SIZE_K = tile[2], num_warps = w, num_stages = 3, permute_x = True, permute_y = False)
        def block(w, n): sync(); t = time.perf_counter(); [go(w) for _ in range(n)]; sync(); return (time.perf_counter() - t) / n * 1e3
        try:
            err = {}
            for w in (4, 8): err[w] = max(float((go(w).float() - r).norm() / r.norm()) for _ in range(20))
            n = max(1, int(60 / block(4, 2))); D = {4: [], 8: []}
            for z in range(10):
                for w in ((4, 8, 8, 4) if z % 2 == 0 else (8, 4, 4, 8)): D[w].append(block(w, n))
            print("DW8", name, tile, "ms 4 warps", round(st.median(D[4]), 3), "8 warps", round(st.median(D[8]), 3), "worst error %", round(100 * err[4], 3), round(100 * err[8], 3), flush = True)
        except Exception as x: print("DW8", name, tile, type(x).__name__, str(x)[:120], flush = True)
    del X, dY, r
