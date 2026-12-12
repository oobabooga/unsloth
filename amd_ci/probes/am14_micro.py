#!/usr/bin/env python3
"""AM14 micro: where does a gfx1151 step lose time per OS? Times the Qwen3-1.7B LoRA GEMM shapes, flash SDPA fwd+bwd,
copy bandwidth, kernel launch / sync overhead and a Triton kernel, under whatever BLAS backend this process starts with,
then again after the runtime preferred_blas_library setter (read back). No unsloth import. Observes only; JSON to --out."""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--iters", type = int, default = 20)
a = ap.parse_args()
res = {"env": {k: os.environ.get(k) for k in ("TORCH_BLAS_PREFER_HIPBLASLT", "DISABLE_ADDMM_HIP_LT", "PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")}}


def save():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f, default = str, indent = 1)


try:
    import torch
    import torch.nn.functional as F
    res.update(torch = torch.__version__, hip = torch.version.hip, device = torch.cuda.get_device_name(0),
               arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "?"), platform = sys.platform)
    dev = "cuda"
    bf = torch.bfloat16

    def tm(fn, iters = a.iters, warm = 3):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        s.record()
        for _ in range(iters):
            fn()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / iters  # ms

    T = 2048
    # (name, M, K, N, layout) out[M,N] = A[M,K] @ B[K,N]; layout: nt = weight stored [N,K] (F.linear), nn, tn (dW)
    SH = [("q_o_fwd", T, 2048, 2048, "nt"), ("kv_fwd", T, 2048, 1024, "nt"), ("gate_up_fwd", T, 2048, 6144, "nt"),
          ("down_fwd", T, 6144, 2048, "nt"), ("down_dX", T, 2048, 6144, "nn"), ("gate_up_dX", T, 6144, 2048, "nn"),
          ("q_dX", T, 2048, 2048, "nn"), ("lora_A_fwd", T, 2048, 16, "nt"), ("lora_B_fwd", T, 16, 6144, "nt"),
          ("lora_dB", 6144, T, 16, "tn"), ("lora_dA", 16, T, 2048, "tn"), ("lm_head_chunk", 512, 2048, 151936 // 4, "nt")]
    torch.manual_seed(0)

    def gemm_suite():
        out = {}
        for name, M, K, N, lay in SH:
            if lay == "nt":
                x = torch.randn(M, K, device = dev, dtype = bf); w = torch.randn(N, K, device = dev, dtype = bf)
                fn = lambda x = x, w = w: F.linear(x, w)
            elif lay == "nn":
                x = torch.randn(M, K, device = dev, dtype = bf); w = torch.randn(K, N, device = dev, dtype = bf)
                fn = lambda x = x, w = w: torch.mm(x, w)
            else:
                x = torch.randn(K, M, device = dev, dtype = bf); w = torch.randn(K, N, device = dev, dtype = bf)
                fn = lambda x = x, w = w: torch.mm(x.t(), w)
            ms = tm(fn)
            out[name] = {"ms": round(ms, 4), "tflops": round(2 * M * K * N / ms / 1e9, 2)}
            # addmm_ with beta (Unsloth LoRA adds into the base output)
        y = torch.randn(T, 6144, device = dev, dtype = bf); xa = torch.randn(T, 16, device = dev, dtype = bf); b = torch.randn(16, 6144, device = dev, dtype = bf)
        out["addmm_lora"] = {"ms": round(tm(lambda: y.addmm_(xa, b, alpha = 2.0)), 4)}
        out["sum_ms"] = round(sum(v["ms"] for v in out.values()), 3)
        return out

    res["blas_start"] = str(torch.backends.cuda.preferred_blas_library())
    res["gemm_start"] = gemm_suite(); save()

    def bias_suite():
        out = {}
        for name, M, K, N, lay in SH:
            if lay == "tn":
                continue
            x = torch.randn(M, K, device = dev, dtype = bf)
            w = torch.randn(N, K, device = dev, dtype = bf) if lay == "nt" else torch.randn(K, N, device = dev, dtype = bf)
            wt = w.t() if lay == "nt" else w
            z = torch.zeros(N, device = dev, dtype = bf)
            o = torch.empty(M, N, device = dev, dtype = bf)
            ref = torch.mm(x, wt)
            torch.addmm(z, x, wt, out = o)
            err = (o.float() - ref.float()).abs().max().item()
            ms = tm(lambda: torch.addmm(z, x, wt, out = o))
            out[name] = {"ms": round(ms, 4), "maxdiff_vs_mm": err}
        out["sum_ms"] = round(sum(v["ms"] for v in out.values()), 3)
        return out
    res["gemm_zero_bias"] = bias_suite(); save()
    # Runtime setter: flip to the other library and read it back
    other = "cublas" if "lt" in res["blas_start"].lower() else "cublaslt"
    try:
        torch.backends.cuda.preferred_blas_library(other)
        res["blas_after_set"] = str(torch.backends.cuda.preferred_blas_library())
        res["gemm_after_set"] = gemm_suite()
        torch.backends.cuda.preferred_blas_library(res["blas_start"].rsplit(".", 1)[-1].lower())
    except Exception as e:
        res["setter_err"] = repr(e)[:300]
    save()

    # SDPA flash fwd+bwd (Qwen3-1.7B: 16 q heads, 8 kv heads, head_dim 128), bs 2, seq 1024, causal
    q = torch.randn(2, 16, 1024, 128, device = dev, dtype = bf, requires_grad = True)
    k = torch.randn(2, 8, 1024, 128, device = dev, dtype = bf, requires_grad = True)
    v = torch.randn(2, 8, 1024, 128, device = dev, dtype = bf, requires_grad = True)
    go = torch.randn(2, 16, 1024, 128, device = dev, dtype = bf)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    sd = {}
    for nm, be in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION), ("math", SDPBackend.MATH), ("default", None)):
        try:
            def f(be = be):
                kk, vv = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
                if be is None:
                    o = F.scaled_dot_product_attention(q, kk, vv, is_causal = True)
                else:
                    with sdpa_kernel([be]):
                        o = F.scaled_dot_product_attention(q, kk, vv, is_causal = True)
                o.backward(go)
            sd[nm] = round(tm(f, iters = 10), 3)
        except Exception as e:
            sd[nm] = repr(e)[:150]
    res["sdpa_fwd_bwd_ms"] = sd; save()

    # Bandwidth: 512 MiB bf16 copy and add
    xb = torch.empty(256 * 2**20, device = dev, dtype = bf).normal_(); yb = torch.empty_like(xb)
    ms = tm(lambda: yb.copy_(xb), iters = 20)
    res["copy_GBps"] = round(2 * xb.numel() * 2 / ms / 1e6, 1)
    ms = tm(lambda: torch.add(xb, xb, out = yb), iters = 20)
    res["add_GBps"] = round(3 * xb.numel() * 2 / ms / 1e6, 1)
    del xb, yb

    # Launch overhead: tiny kernels, host enqueue time without sync, and device time
    s = torch.zeros(1024, device = dev)
    torch.cuda.synchronize()
    for _ in range(200):
        s.add_(1)
    torch.cuda.synchronize()
    N = 20000
    t0 = time.perf_counter()
    for _ in range(N):
        s.add_(1)
    t1 = time.perf_counter(); torch.cuda.synchronize(); t2 = time.perf_counter()
    res["launch_us_host"] = round((t1 - t0) / N * 1e6, 2)
    res["launch_us_total"] = round((t2 - t0) / N * 1e6, 2)
    t0 = time.perf_counter()
    for _ in range(2000):
        torch.cuda.synchronize()
    res["sync_idle_us"] = round((time.perf_counter() - t0) / 2000 * 1e6, 2)
    t0 = time.perf_counter()
    for _ in range(2000):
        s.add_(1); torch.cuda.synchronize()
    res["launch_sync_roundtrip_us"] = round((time.perf_counter() - t0) / 2000 * 1e6, 2)
    t0 = time.perf_counter()
    for _ in range(2000):
        s[0].item()
    res["item_us"] = round((time.perf_counter() - t0) / 2000 * 1e6, 2)
    save()

    # Triton: a vector add (codegen + launcher)
    try:
        import triton, triton.language as tl
        res["triton"] = triton.__version__

        @triton.jit
        def _add(X, Y, O, n, BLOCK: tl.constexpr):
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = i < n
            tl.store(O + i, tl.load(X + i, mask = m) + tl.load(Y + i, mask = m), mask = m)

        xs = torch.randn(64 * 2**20, device = dev, dtype = bf); ys = torch.randn_like(xs); os_ = torch.empty_like(xs)
        n = xs.numel()
        g = (triton.cdiv(n, 1024),)
        ms = tm(lambda: _add[g](xs, ys, os_, n, BLOCK = 1024), iters = 20)
        res["triton_add_GBps"] = round(3 * n * 2 / ms / 1e6, 1)
        xt = torch.randn(1024, device = dev); yt = torch.randn_like(xt); ot = torch.empty_like(xt)
        for _ in range(100):
            _add[(1,)](xt, yt, ot, 1024, BLOCK = 1024)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5000):
            _add[(1,)](xt, yt, ot, 1024, BLOCK = 1024)
        t1 = time.perf_counter(); torch.cuda.synchronize(); t2 = time.perf_counter()
        res["triton_launch_us_host"] = round((t1 - t0) / 5000 * 1e6, 2)
        res["triton_launch_us_total"] = round((t2 - t0) / 5000 * 1e6, 2)
    except Exception as e:
        res["triton_err"] = repr(e)[:300]
    res["stage"] = "done"
except BaseException as e:
    res["error"] = repr(e)[:1500]
    res["traceback"] = traceback.format_exc()[-3000:]
save()
