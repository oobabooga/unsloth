# bf16 attention forward / backward variants and LM head chunk sizes, at Gemma 3 1B and Qwen3 0.6B shapes.
import os, time, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("THR", torch.get_num_threads())))
def med(f, n=9, warm=2):
    for _ in range(warm): f()
    t = []
    for _ in range(n): s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    return 1e3 * sorted(t)[n // 2]
class Manual(torch.autograd.Function):
    """flash kernel forward, backward from whole batched GEMMs."""
    @staticmethod
    def forward(c, q, k, v, mask, causal, dt):
        c.save_for_backward(q, k, v); c.a = (mask, causal, dt)
        return F.scaled_dot_product_attention(q, k, v, mask, is_causal=causal)
    @staticmethod
    def backward(c, g):
        q, k, v = c.saved_tensors; mask, causal, dt = c.a; s = q.shape[-1] ** -0.5
        Q, K, V, G = (x.to(dt) for x in (q, k, v, g))
        a = (Q @ K.mT).float().mul_(s)
        if causal: a.masked_fill_(torch.ones(a.shape[-2:], dtype=torch.bool).triu_(1), float("-inf"))
        elif mask is not None: a.masked_fill_(~mask, float("-inf")) if mask.dtype == torch.bool else a.add_(mask)
        a = a.softmax(-1); A = a.to(dt)
        dv = A.mT @ G
        dA = (G @ V.mT).float(); dA -= (dA * a).sum(-1, keepdim=True); dA *= a; dA *= s; D = dA.to(dt)
        dq = D @ K; dk = D.mT @ Q
        r = lambda x, y: (x.sum(1, keepdim=True) if x.shape[1] != y.shape[1] else x).to(y.dtype)
        return r(dq, q), r(dk, k), r(dv, v), None, None, None
print("M2 threads", torch.get_num_threads(), torch.backends.cpu.get_cpu_capability(), flush=True)
b16, f32 = torch.bfloat16, torch.float32
for name, B, H, KV, D in (("gemma1b", 2, 4, 1, 256), ("qwen06", 2, 16, 8, 128)):
    for L in (128, 512, 1024, 2048):
        torch.manual_seed(0)
        q0 = torch.randn(B, H, L, D); k0 = torch.randn(B, KV, L, D); v0 = torch.randn(B, KV, L, D); g0 = torch.randn(B, H, L, D) * 1e-3
        cm = torch.ones(L, L, dtype=torch.bool).tril()[None, None].expand(B, 1, L, L).contiguous(); fm = torch.zeros(B, 1, L, L).masked_fill_(~cm, torch.finfo(b16).min).to(b16)
        ref = None
        for kv in ("expand", "copy", "raw"):
            for m in ("causal", "bool", "float"):
                if m == "float" and kv != "expand": continue
                for kern in ("bf16", "fp32", "man_bf16", "man_fp32"):
                    if kern.startswith("man") and (kv != "expand" or m == "float"): continue
                    if kv == "raw" and KV != 1: continue
                    dt = f32 if kern == "fp32" else b16
                    leaves = [x.to(b16).requires_grad_() for x in (q0, k0, v0)]; g = g0.to(b16); r = {}
                    def fwd():
                        q, k, v = leaves
                        if kv != "raw":
                            k, v = (x[:, :, None].expand(B, KV, H // KV, L, D).reshape(B, H, L, D) if kv == "copy" or KV != 1 else x.expand(B, H, L, D) for x in (k, v))
                        mask = None if m == "causal" else cm if m == "bool" else fm.to(dt)
                        if kern.startswith("man"): r["o"] = Manual.apply(q, k, v, mask, m == "causal", b16 if kern == "man_bf16" else f32)
                        else: r["o"] = F.scaled_dot_product_attention(q.to(dt), k.to(dt), v.to(dt), mask, is_causal=m == "causal").to(b16)
                    def bwd():
                        r["g"] = torch.autograd.grad(r["o"], leaves, g, retain_graph=True)
                    try:
                        tf = med(fwd, 5); fwd(); tb = med(bwd, 5 if L > 1000 else 9)
                    except Exception as e: print("M2 err", name, L, kv, m, kern, str(e)[:150], flush=True); continue
                    if ref is None:
                        ex = [x.to(b16).double().requires_grad_() for x in (q0, k0, v0)]
                        rep = lambda x: x[:, :, None].expand(B, KV, H // KV, L, D).reshape(B, H, L, D)
                        o = F.scaled_dot_product_attention(ex[0], rep(ex[1]), rep(ex[2]), None, is_causal=True)
                        ref = torch.autograd.grad(o, ex, g.double())
                    err = max(((a.double() - b).norm() / b.norm()).item() for a, b in zip(r["g"], ref))
                    print(f"M2 {name} L={L} kv={kv} mask={m} {kern}: fwd {tf:.2f} bwd {tb:.2f} ms relerr {err:.1e}", flush=True)
for V, H in ((262144, 1152), (151936, 1024)):
    w = torch.randn(V, H, dtype=b16) * 0.02; h = torch.randn(1024, H, dtype=b16); lab = torch.randint(0, V, (1024,))
    for rows in (32, 64, 110, 128, 192, 256, 384, 512, 1024):
        z = (h[:rows] @ w.t()); a = med(lambda: h[:rows] @ w.t(), 5); b = med(lambda: z @ w, 5)
        e = med(lambda: torch.softmax(z.float(), -1).to(b16), 5); n = 1024 / rows
        print(f"M2 head V={V} rows={rows}: per 1024 rows fwd {a*n:.0f} bwd {b*n:.0f} elementwise {e*n:.0f} total {(a+b+e)*n:.0f} ms", flush=True)
    try:
        from unsloth_zoo.cpu.ops import chunked_linear_cross_entropy as C
        for rows in (32, 64, 110, 128, 192, 256, 384, 512, 1024):
            hh = h.clone().requires_grad_()
            def f():
                with torch.autocast("cpu", dtype=b16): C(hh, w, lab, chunk_rows=rows).backward()
            print(f"M2 ce V={V} rows={rows}: {med(f, 7):.0f} ms", flush=True)
    except Exception as e: print("M2 ce err", str(e)[:200], flush=True)
