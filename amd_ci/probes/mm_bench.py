"""What the card can do: plain matmul rate, copy rate, SDPA kernels, few-row decode linears, launch cost. JSON to argv[1]."""
import json, os, sys, time, traceback
os.environ["UNSLOTH_ROCM_SKINNY_LINEAR"] = "all"
os.environ["UNSLOTH_CUDA_SKINNY_LINEAR"] = "all"
CPU = "--cpu" in sys.argv
import torch
import torch.nn.functional as F
out = {"torch": torch.__version__, "hip": torch.version.hip}
dev = "cpu" if CPU else "cuda"
sync = (lambda: None) if CPU else torch.cuda.synchronize
S = 16 if CPU else 1
if not CPU:
    p = torch.cuda.get_device_properties(0)
    out.update(gpu = p.name, arch = getattr(p, "gcnArchName", None), gb = round(p.total_memory / 2**30, 1))


def save():
    json.dump(out, open(sys.argv[1], "w"), indent = 1)


def bench(fn, min_s = 0.15, reps = 3):
    fn(); fn(); sync()
    t = time.perf_counter(); fn(); sync()
    one = max(time.perf_counter() - t, 1e-6)
    n = 1 if CPU else max(3, min(3000, int(min_s / one)))
    r = []
    for _ in range(reps):
        sync(); t = time.perf_counter()
        for _ in range(n):
            fn()
        sync(); r.append((time.perf_counter() - t) / n)
    return sorted(r)[len(r) // 2] * 1e6   # us


def safe(d, k, fn):
    try:
        d[k] = fn()
    except Exception as e:
        d[k] = f"{type(e).__name__}: {str(e)[:160]}"
        traceback.print_exc()


R = lambda *s, dt = torch.bfloat16: torch.randn(*s, device = dev, dtype = torch.float32).to(dt)
set_blas = getattr(torch.backends.cuda, "preferred_blas_library", None)
LIBS = ["cublas", "cublaslt"] if not CPU else ["cublas"]
for lib in LIBS:
    if not CPU and torch.version.hip:
        set_blas(lib); out.setdefault("blas_readback", {})[lib] = str(set_blas())
    o = out[lib] = {}
    for dt, dn in ((torch.bfloat16, "bf16"), (torch.float16, "fp16"), (torch.float32, "fp32")):
        n = 4096 // S
        X, W = R(n, n, dt = dt), R(n, n, dt = dt)
        us = bench(lambda: X @ W); o[f"peak_tflops_{dn}"] = round(2 * n**3 / us / 1e6, 3)
    # training shapes: M tokens, W [N, K]
    for M in (512, 1600, 2048):
        for N, K in ((3072, 1024), (1024, 3072), (1024, 1024), (8192, 2048), (2048, 8192)):
            for dt, dn in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
                if dn == "fp16" and M != 1600:
                    continue
                m, nn, k = M // S, N // S, K // S
                X, W, G = R(m, k, dt = dt), R(nn, k, dt = dt), R(m, nn, dt = dt)
                A, B, H = R(16, k, dt = dt), R(nn, 16, dt = dt), R(m, 16, dt = dt)
                row = {}
                safe(row, "fwd", lambda: round(bench(lambda: X @ W.T, 0.05), 1))
                safe(row, "bwd", lambda: round(bench(lambda: G @ W, 0.05), 1))
                safe(row, "loraA", lambda: round(bench(lambda: X @ A.T, 0.05), 1))
                safe(row, "loraB", lambda: round(bench(lambda: H @ B.T, 0.05), 1))
                safe(row, "gradA", lambda: round(bench(lambda: H.T @ X, 0.05), 1))
                safe(row, "gradB", lambda: round(bench(lambda: G.T @ H, 0.05), 1))
                if isinstance(row["fwd"], float):
                    row["fwd_tflops"] = round(2 * m * nn * k / row["fwd"] / 1e6, 2)
                    row["bwd_tflops"] = round(2 * m * nn * k / row["bwd"] / 1e6, 2)
                o[f"train M{M} N{N} K{K} {dn}"] = row
    save()
    # decode rows: base alone, base + LoRA in three GEMMs
    for M in (1, 4, 8, 16):
        for N, K in ((3072, 1024), (1024, 3072), (1024, 1024), (8192, 2048), (2048, 8192), (4096, 4096)):
            nn, k = N // S, K // S
            X, W, A, B = R(M, k), R(nn, k), R(16, k), R(nn, 16)
            row = {}
            safe(row, "base", lambda: round(bench(lambda: F.linear(X, W), 0.04), 1))
            safe(row, "base+lora", lambda: round(bench(lambda: torch.addmm(F.linear(X, W), F.linear(X, A), B.T), 0.04), 1))
            o[f"decode M{M} N{N} K{K}"] = row
    save()
if not CPU and torch.version.hip:
    set_blas("cublas")
n = 2**28 // S
x = torch.empty(n, dtype = torch.float32, device = dev); y = torch.empty_like(x)
out["copy_GBps(read+write)"] = round(2 * 4 * n / bench(lambda: y.copy_(x)) / 1e3, 1)
out["read_GBps(sum)"] = round(4 * n / bench(lambda: x.sum()) / 1e3, 1)
del x, y
z = torch.zeros(64, device = dev)
for k in range(1 if CPU else 2):
    sync(); t = time.perf_counter()
    for _ in range(2000): z.add_(1)
    c = time.perf_counter(); sync(); e = time.perf_counter()
    out["aten_launch_us(cpu, wall)"] = [round((c - t) * 500, 2), round((e - t) * 500, 2)]
save()
# SDPA kernels: forward and forward + backward
from torch.nn.attention import SDPBackend as SB, sdpa_kernel
if not CPU:
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
sd = out["sdpa_us"] = {}
for dn, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
    for B_, H, L, D in ((2, 16, 512, 64), (2, 16, 1024, 64), (1, 16, 2048, 64), (2, 32, 1024, 128)):
        if CPU: L = 32
        for bn, bk in (("flash", SB.FLASH_ATTENTION), ("eff", SB.EFFICIENT_ATTENTION), ("math", SB.MATH)):
            q, k_, v = (R(B_, H, L, D, dt = dt).requires_grad_() for _ in range(3))
            def f(bw = True):
                with sdpa_kernel(bk):
                    o_ = F.scaled_dot_product_attention(q, k_, v, is_causal = True)
                if bw:
                    torch.autograd.grad(o_, (q, k_, v), torch.ones_like(o_))
            row = {}
            safe(row, "fwd", lambda: round(bench(lambda: f(False), 0.05), 1))
            if isinstance(row["fwd"], float):
                safe(row, "fwd+bwd", lambda: round(bench(f, 0.05), 1))
            sd[f"{dn} B{B_} H{H} L{L} D{D} {bn}"] = row
save()
# our one-pass decode linear
if not CPU:
    from unsloth.kernels import rocm_skinny_linear as sk
    sk._ARCHS = sk._ARCHS + (str(out["arch"]).split(":")[0],)
    s = out["skinny_us"] = {}
    out["skinny_ok"] = sk.skinny_linear_supported(torch.device("cuda", 0))
    CFG = [(64, 64, 2, None, 2), (64, 64, 4, None, 2), (32, 64, 2, None, 2), (64, 128, 2, None, 2), (64, 64, 2, 1, 2), (32, 32, 2, None, 2), (128, 64, 4, None, 2)]
    for M in (1, 4, 8, 16):
        for N, K in ((3072, 1024), (1024, 3072), (1024, 1024), (8192, 2048), (2048, 8192), (4096, 4096)):
            X, W, A, B = R(M, K), R(N, K), R(16, K), R(N, 16)
            ref = X.float() @ W.float().T + (X.float() @ A.float().T) @ B.float().T
            row = {}
            for c in CFG if M in (1, 4) else CFG[:2]:
                d = sk.pick_config(N, K)
                cc = (c[0], c[1], c[2], d[3] if c[3] is None else c[3], c[4])
                def run():
                    got = sk.skinny_linear(X, W, A, B, 1.0, config = cc)
                    err = ((got.float() - ref).norm() / ref.norm()).item()
                    return [round(bench(lambda: sk.skinny_linear(X, W, A, B, 1.0, config = cc), 0.04), 1), f"{err:.1e}"]
                safe(row, str(cc), run)
            three = torch.addmm(F.linear(X, W), F.linear(X, A), B.T)
            row["err_3gemm"] = f"{((three.float() - ref).norm() / ref.norm()).item():.1e}"
            s[f"M{M} N{N} K{K}"] = row
            save()
save()
print("bench done")
