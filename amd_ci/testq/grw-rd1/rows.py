# rows.py OUTFILE : the HIP C++ kernels for NF4 rows, built with or without dual instructions: ms and values
import sys, time, torch, unsloth; from unsloth.kernels import nf4_rows_hip as R, hip_runtime as H; from unsloth._triton_dual_issue import enabled
g = torch.Generator().manual_seed(1); keep = {}; print("ROWS dual instructions", "off" if enabled() else "on", H.arch(0), "most rows", R.most_rows(0))
for N, K in ((1024, 1024), (4096, 4096), (12288, 4096)):
    W = torch.randint(0, 256, (N * K // 2,), dtype = torch.uint8, generator = g); b = N * K // 64; ab = torch.rand(b, generator = g) * 0.02; lv = torch.linspace(-1, 1, 16); lv[7] = 0
    codes = torch.stack([W >> 4, W & 15], 1).reshape(-1, 64).long(); D = (lv[codes] * ab[:, None]).view(N, K).cuda(); w, a, l = W.cuda(), ab.cuda(), lv.cuda()
    for M in (1, 8, 32, 128):
        x = torch.randn(M, K, generator = g).to("cuda", torch.bfloat16); f = lambda: R.nf4_rows(x, w, a, None, None, None, l, N); o = f()
        if o is None: print("ROWS none", M, N, K); continue
        [f() for _ in range(10)]; torch.cuda.synchronize(); T = []
        for _ in range(30):
            q = time.perf_counter(); [f() for _ in range(20)]; torch.cuda.synchronize(); T.append((time.perf_counter() - q) * 50)
        T.sort(); want = x.float() @ D.T; print(f"ROWS M {M} N {N} K {K} ms {T[15]:.4f} low {T[2]:.4f} error {float((o.float() - want).norm() / want.norm()):.6f}", flush = True); keep[(M, N, K)] = o.cpu()
torch.save(keep, sys.argv[1])
