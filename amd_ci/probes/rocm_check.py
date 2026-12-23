#!/usr/bin/env python3
"""One check per process on one torch build: does the operation run on this AMD card, is it right, how fast is it."""
import json
import sys
import time

name, out = sys.argv[1], sys.argv[2]
r = {"check": name, "ok": False}
import torch  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
bf = torch.bfloat16


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


def bench(fn, n = 20 if dev == "cuda" else 1):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(n):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t)
    return round(sorted(ts)[len(ts) // 2] * 1000, 3)


def rel(x, ref):
    return float((x.float() - ref.float()).norm() / ref.float().norm())


def versions():
    import importlib.metadata as m
    r["v"] = {p: next((m.version(q) for q in (p, p + "-rocm") if _has(m, q)), None)
              for p in ("torch", "triton", "torchvision", "bitsandbytes", "transformers", "trl", "peft")}
    r["hip"], r["arch"] = torch.version.hip, getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if dev == "cuda" else None
    r["arch_list"] = torch.cuda.get_arch_list() if dev == "cuda" else None


def _has(m, q):
    try:
        m.version(q)
        return True
    except m.PackageNotFoundError:
        return False


def matmul():
    n = 4096 if dev == "cuda" else 256
    a, b = torch.randn(n // 2, n, device = dev, dtype = bf), torch.randn(n, n, device = dev, dtype = bf)
    r["ms"], r["rel"] = bench(lambda: a @ b), rel(a @ b, a.float() @ b.float())


def sdpa(masked, heads = 16, hd = 64):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    L = 512 if dev == "cuda" else 32
    q, k, v = (torch.randn(2, heads, L, hd, device = dev, dtype = bf, requires_grad = True) for _ in range(3))
    m = torch.ones(L, L, device = dev, dtype = torch.bool).tril()[None, None].expand(2, 1, L, L).contiguous() if masked else None
    f = torch.nn.functional.scaled_dot_product_attention
    kw = dict(attn_mask = m, is_causal = not masked)
    with sdpa_kernel([SDPBackend.MATH]):
        y0 = f(q, k, v, **kw)
        g0 = torch.autograd.grad(y0.float().square().sum(), q)[0]

    def step():
        y = f(q, k, v, **kw)
        return y, torch.autograd.grad(y.float().square().sum(), q)[0]
    r["default_ms"] = bench(step)
    for b in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH"):
        try:
            with sdpa_kernel([getattr(SDPBackend, b)]):
                y, g = step()
                r[b] = {"ms": bench(step), "rel": rel(y, y0), "rel_grad": rel(g, g0)}
        except RuntimeError as e:
            r[b] = str(e).splitlines()[0][:200]


def grouped_mm():
    x = torch.randn(4096, 1024, device = dev, dtype = bf, requires_grad = True)
    w = torch.randn(32, 1024, 768, device = dev, dtype = bf, requires_grad = True)
    off = torch.arange(1, 33, device = dev, dtype = torch.int32) * 128

    c = torch.randn(4096, 768, device = dev, dtype = bf)   # y.sum()'s expanded gradient has zero strides: refused

    def step():
        y = torch._grouped_mm(x, w, offs = off)
        x.grad = w.grad = None
        (y * c).sum().backward()
        return y
    y = step()
    ref = torch.cat([x[i * 128:(i + 1) * 128].float() @ w[i].float() for i in range(32)])
    r["rel"], r["ms"] = rel(y, ref), bench(step)
    r["rel_grad"] = rel(w.grad[3], x[384:512].detach().float().T @ c[384:512].float())


def flex_compile():
    import os
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    r["cache"] = os.environ.get("HOME")
    fn = torch.compile(flex_attention, dynamic = False)
    ts = []
    for L in (128, 192, 256, 320):
        q, k, v = (torch.randn(2, 4, L, 256, device = dev, dtype = bf, requires_grad = True) for _ in range(3))
        bm = create_block_mask(lambda b, h, i, j: i >= j, None, None, L, L, device = dev)
        sync()
        t = time.perf_counter()
        y = fn(q, k, v, block_mask = bm)
        y.sum().backward()
        sync()
        ts.append(round(time.perf_counter() - t, 2))
    r["seconds_per_new_length"] = ts
    r["rel"] = rel(y, torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal = True))


def flex_dynamic():
    """Gradients of flex_attention at changing lengths, symbolic and static, against SDPA in float32 on the same inputs."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    r["rows"] = []
    for n in ("recompile_limit", "cache_size_limit"):  # torch stops compiling after 8 variants
        if hasattr(torch._dynamo.config, n): setattr(torch._dynamo.config, n, 128)
    for mode in ("dynamic", "static"):
        for win in (0, 48):
            fn = torch.compile(lambda *x, **k: flex_attention(*x, **k), dynamic = mode == "dynamic")
            for L in ((32, 24, 320, 131, 24, 200, 257, 64) if mode == "dynamic" else (32, 24, 131)):
                torch.manual_seed(L)
                q, k, v = (torch.randn(2, 4, L, 256, device = dev, dtype = bf, requires_grad = dev == "cuda") for _ in range(3))
                rule = (lambda b, h, i, j: i >= j) if not win else (lambda b, h, i, j: (i >= j) & (i - j < win))
                bm = create_block_mask(rule, None, None, L, L, device = dev)
                sync(); t = time.perf_counter()
                y = fn(q, k, v, block_mask = bm); g = torch.autograd.grad(y.float().square().sum(), (q, k, v)) if dev == "cuda" else (); sync()
                sec = round(time.perf_counter() - t, 2)
                Q, K, V = (x.detach().float().requires_grad_() for x in (q, k, v))
                i, j = torch.arange(L, device = dev)[:, None], torch.arange(L, device = dev)[None]
                m = (i >= j) if not win else (i >= j) & (i - j < win)
                Y = torch.nn.functional.scaled_dot_product_attention(Q, K, V, attn_mask = m); G = torch.autograd.grad(Y.square().sum(), (Q, K, V))
                r["rows"].append([mode, win, L, sec, bool(torch.isfinite(y).all() and all(torch.isfinite(x).all() for x in g)),
                                  round(rel(y, Y), 5), [round(rel(x, X), 5) for x, X in zip(g, G)]]); print(r["rows"][-1], flush = True)


def bnb():
    import bitsandbytes as b
    r["version"] = b.__version__
    lin = torch.nn.Linear(2048, 2048, bias = False).to(bf)
    q = b.nn.Linear4bit(2048, 2048, bias = False, compute_dtype = bf, quant_type = "nf4")
    q.weight = b.nn.Params4bit(lin.weight.data.clone(), requires_grad = False, quant_type = "nf4")
    q = q.to(dev)
    x = torch.randn(512, 2048, device = dev, dtype = bf)
    d = b.functional.dequantize_4bit(q.weight.data, q.weight.quant_state)
    r["rel_dequant"] = rel(d, lin.weight.data.to(dev))
    r["rel"], r["ms"] = rel(q(x), x.float() @ d.float().T), bench(lambda: q(x))
    p = torch.nn.Parameter(torch.randn(1024, 64, device = dev))
    o = b.optim.AdamW8bit([p], lr = 1e-2)
    before = p.detach().clone()
    for _ in range(3):
        p.grad = torch.ones_like(p)
        o.step()
    r["adamw8bit_moved"] = float((p.detach() - before).mean())
    assert abs(r["adamw8bit_moved"] + 0.03) < 0.005, r["adamw8bit_moved"]


def triton_kernel():
    import triton
    import triton.language as tl
    r["version"] = triton.__version__

    @triton.jit
    def add(x, o, n, B: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B)
        tl.store(o + i, tl.load(x + i, mask = i < n) * 2 + 1, mask = i < n)
    x = torch.randn(100000, device = dev)
    o = torch.empty_like(x)
    t = time.perf_counter()
    add[((x.numel() + 1023) // 1024,)](x, o, x.numel(), B = 1024)
    sync()
    r["compile_s"] = round(time.perf_counter() - t, 2)
    assert torch.equal(o, x * 2 + 1)


def compile_mlp():
    m = torch.nn.Sequential(torch.nn.Linear(512, 2048), torch.nn.SiLU(), torch.nn.Linear(2048, 512)).to(dev, bf)
    x = torch.randn(1024, 512, device = dev, dtype = bf)
    c = torch.compile(m)
    t = time.perf_counter()
    y = c(x)
    y.sum().backward()
    sync()
    r["compile_s"], r["rel"], r["ms"], r["eager_ms"] = round(time.perf_counter() - t, 2), rel(y, m(x)), bench(lambda: c(x)), bench(lambda: m(x))


def unsloth_import():
    t = time.perf_counter()
    import unsloth
    r["s"], r["file"], r["bf16"] = round(time.perf_counter() - t, 2), unsloth.__file__, unsloth.is_bfloat16_supported()


CH = dict(versions = versions, matmul = matmul, sdpa_causal = lambda: sdpa(False), sdpa_masked = lambda: sdpa(True),
          sdpa_hd256 = lambda: sdpa(True, 4, 256), grouped_mm = grouped_mm, flex_compile = flex_compile, flex_dynamic = flex_dynamic, bnb = bnb,
          triton_kernel = triton_kernel, compile_mlp = compile_mlp, unsloth_import = unsloth_import)
if __name__ == "__main__":
    try:
        CH[name]()
        r["ok"] = True
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    json.dump(r, open(out, "w"), indent = 1, default = str)
