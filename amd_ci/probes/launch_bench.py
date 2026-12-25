"""Cost of a GPU launch and of a host sync, and a few decode-size operations. argv: OUT [--cpu]. Each row: enqueue_us (CPU time per call while
the queue is filled) and total_us (until the GPU is done). total = enqueue: the CPU / driver is the limit; total >> enqueue: the GPU is."""
import json, os, sys, time
CPU = "--cpu" in sys.argv
import torch
r = {"env": {k: v for k, v in os.environ.items() if k.startswith(("HIP", "HSA", "GPU_", "AMD_", "DEBUG_", "TORCH_BLAS"))}, "torch": torch.__version__, "hip": torch.version.hip, "platform": sys.platform, "rows": {}}
dev = "cpu" if CPU else "cuda"; sync = (lambda: None) if CPU else torch.cuda.synchronize
r["gpu"] = None if CPU else torch.cuda.get_device_properties(0).name
save = lambda: json.dump(r, open(sys.argv[1], "w"), indent = 1)


def row(name, fn, n = 2000, reps = 5):
    try:
        for _ in range(20): fn()
        sync(); v = []
        for _ in range(reps):
            sync(); t = time.perf_counter()
            for _ in range(n): fn()
            a = time.perf_counter(); sync(); v.append((time.perf_counter() - t, a - t))
        v.sort(); r["rows"][name] = {"total_us": round(v[reps // 2][0] / n * 1e6, 2), "enqueue_us": round(sorted(x[1] for x in v)[reps // 2] / n * 1e6, 2), "min_us": round(v[0][0] / n * 1e6, 2)}
    except Exception as e: r["rows"][name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    print(name, r["rows"][name], flush = True); save()


b = torch.bfloat16; R = lambda *s: torch.randn(*s, device = dev).to(b)
with torch.no_grad():
    x = torch.ones(16, device = dev); o = torch.empty_like(x)
    row("tiny add (launch)", lambda: torch.add(x, x, out = o))
    row("tiny copy on the GPU", lambda: o.copy_(x))
    row("tiny add, 1 launch + sync", lambda: (torch.add(x, x, out = o), sync()), 300)
    row("tiny add, 10 launches + sync", lambda: ([torch.add(x, x, out = o) for _ in range(10)], sync()), 100)
    row("tiny add, 100 launches + sync", lambda: ([torch.add(x, x, out = o) for _ in range(100)], sync()), 20)
    row("read one number (.item)", lambda: x[0].item(), 300)
    h, A, B, W = R(4, 1024), R(1024, 16), R(16, 1024), R(1024, 1024)
    row("LoRA A, 4 rows: [4,1024] @ [1024,16]", lambda: h @ A)
    y = R(4, 16); z = R(4, 1024)
    row("LoRA B, 4 rows: [4,16] @ [16,1024]", lambda: y @ B)
    row("LoRA B as addmm_", lambda: z.addmm_(y, B))
    row("base 16-bit, 4 rows: [4,1024] @ [1024,1024]", lambda: h @ W)
    H, L = R(4, 1, 1024), R(151936, 1024)
    row("lm_head, 4 rows", lambda: torch.nn.functional.linear(h, L), 60)
    big = R(4096, 4096); row("matmul 4096 bf16 (2 x 4096^3 flop)", lambda: big @ big, 4)
    f = big.half(); row("matmul 4096 fp16", lambda: f @ f, 4)
    c = torch.empty(64 << 20, dtype = torch.uint8, device = dev); d = torch.empty_like(c); row("copy 64 MB", lambda: d.copy_(c), 20)
    try:
        import unsloth, bitsandbytes as bnb
        r["bnb"] = [getattr(bnb, "__version__", None), bnb.__file__, bool(getattr(bnb, "__unsloth_shim__", False))]
        for n, k in ((1024, 1024), (3072, 1024), (1024, 3072)):
            m = bnb.nn.Linear4bit(k, n, bias = False, compute_dtype = b, quant_type = "nf4").to(dev)
            xx = R(4, 1, k); row(f"4-bit linear, 4 rows, {k} to {n}", lambda: m(xx), 1000)
        try:
            from unsloth.kernels import nf4_lora_rows_hip as L
            for n, k in ((1024, 1024), (3072, 1024), (1024, 3072)):
                m = bnb.nn.Linear4bit(k, n, bias = False, compute_dtype = b, quant_type = "nf4").to(dev); w = m.weight; xx = R(4, 1, k); a1, b1 = R(16, k), R(n, 16)
                row(f"4-bit base + LoRA in one launch, {k} to {n}", lambda: L.nf4_lora_linear(xx, w, w.quant_state, a1, b1, 1.0), 1000)
            r["one_launch"] = [L.STATS["calls"], str(L._FAILED)[:600]]
        except ImportError: pass
        from unsloth.kernels import rocm_skinny_linear as sk
        q = R(4, 1024); out = R(4, 1024); AA, BB = R(16, 1024), R(1024, 16)
        if sk.skinny_linear_supported(q.device): row("our fused base + LoRA kernel, 4 rows", lambda: sk.skinny_linear(q, W, AA, BB, 1.0, out))
    except Exception as e: r["unsloth_error"] = f"{type(e).__name__}: {str(e)[:400]}"
save(); print("LAUNCH done", flush = True)
