# expert gradient kernel: row range from scalar loads (ROCm today) against the vector form, A B B A, at the sizes of real models; and one Gemma 3 step with compiled layers on and off is timed by gemma3.py
import torch, time, statistics as st, unsloth
from unsloth.kernels.moe.grouped_gemm import interface as gi
real = gi.is_rocm_torch; sync = torch.cuda.synchronize
def routing(E, T): g = torch.Generator().manual_seed(0); w = torch.exp(0.55 * torch.randn(E, generator = g)); return torch.bincount(torch.multinomial(w, T, replacement = True, generator = g), minlength = E).to("cuda", torch.int32)
for name, E, N, K, T, topk in (("Qwen3-30B-A3B down", 128, 2048, 768, 2048, 8), ("Qwen3-30B-A3B gate+up", 128, 1536, 2048, 2048, 8), ("Qwen3-30B-A3B gate+up, short", 128, 1536, 2048, 256, 8), ("256 experts gate+up", 256, 1024, 2048, 2048, 8), ("gpt-oss-20b gate+up", 32, 5760, 2880, 2048, 4), ("LoRA A of 128 experts", 128, 16, 2048, 2048, 8)):
    for dt in (torch.bfloat16,):
        X = torch.randn(T, K, device = "cuda", dtype = dt); dY = torch.randn(T * topk, N, device = "cuda", dtype = dt) / 64; m = routing(E, T * topk); ga = torch.randperm(T * topk, device = "cuda").to(torch.int32)
        def go(vector):
            gi.is_rocm_torch = (lambda m = None: False) if vector else real
            try: return gi._grouped_gemm_dW_impl(X, dY, m, ga, topk, BLOCK_SIZE_M = 64, BLOCK_SIZE_N = 16 if N < 64 else 64, BLOCK_SIZE_K = 128, num_warps = 4, num_stages = 2, permute_x = True, permute_y = False)
            finally: gi.is_rocm_torch = real
        try:
            a, b = go(False), go(True); same = torch.equal(a, b); del a, b
            def block(v, n): sync(); t = time.perf_counter(); [go(v) for _ in range(n)]; sync(); return (time.perf_counter() - t) / n * 1e3
            block(False, 2); n = max(1, int(60 / block(True, 2))); S, V = [], []
            for r in range(12):
                for v in ((False, True, True, False) if r % 2 == 0 else (True, False, False, True)): (V if v else S).append(block(v, n))
            print("SPEED", name, "scalar ms", round(st.median(S), 3), "vector ms", round(st.median(V), 3), "gain", f"{100 * (st.median(S) / st.median(V) - 1):.1f}%", "same bits", same, "spread", round(100 * (max(S) / min(S) - 1), 1), flush = True)
        except Exception as x: print("SPEED", name, type(x).__name__, str(x)[:150], flush = True)
        del X, dY
