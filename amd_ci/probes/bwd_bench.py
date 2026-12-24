"""Our tiled attention kernels: wide tile sweep of the backward (dq, dkdv, dk, dv) and the forward per head width, against the call the
product makes today. argv: OUT [widths, default 128,64,256,512]"""
import json, sys, time, traceback
import unsloth, torch, triton
import torch.nn.functional as F
from unsloth.kernels import large_head_attention as lh
dev, P = "cuda", torch.cuda.get_device_properties(0)
r = {"torch": torch.__version__, "hip": torch.version.hip, "arch": getattr(P, "gcnArchName", P.name), "triton": triton.__version__, "rows": {}, "errors": []}
save = lambda: json.dump(r, open(sys.argv[1], "w"), indent = 1)
sync = torch.cuda.synchronize; T0 = time.time()


def timed(fn, budget = 0.03, reps = 5):
    fn(); sync(); t = time.perf_counter(); fn(); sync()
    n = max(1, min(200, int(budget / max(time.perf_counter() - t, 1e-6)))); v = []
    for _ in range(reps):
        sync(); t = time.perf_counter()
        for _ in range(n): fn()
        sync(); v.append((time.perf_counter() - t) / n * 1e6)
    return round(sorted(v)[reps // 2], 1)


# name, heads, kv heads, width, length, window
SHAPES = [("qwen 800", 16, 8, 128, 800, None), ("qwen 2048", 16, 8, 128, 2048, None), ("llama 800", 32, 8, 64, 800, None), ("llama 2048", 32, 8, 64, 2048, None),
          ("gemma4 local 800", 8, 1, 256, 800, 512), ("gemma4 local 2048", 8, 1, 256, 2048, 512), ("gemma4 global 800", 8, 1, 512, 800, None), ("gemma4 global 2048", 8, 1, 512, 2048, None)]
widths = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "128,64,256,512").split(",")]
BW = [(32, 32, 4, 1), (64, 32, 4, 1), (32, 32, 8, 1), (64, 32, 8, 1), (128, 32, 8, 1), (128, 32, 4, 1), (32, 16, 4, 1), (64, 16, 4, 1), (128, 16, 4, 1), (16, 32, 4, 1), (16, 16, 4, 1), (64, 64, 8, 1), (128, 64, 8, 1), (64, 64, 16, 1), (128, 64, 16, 1), (128, 128, 16, 1)]
FW = [(64, 64, 4, 1), (64, 32, 4, 2), (64, 32, 4, 1), (128, 64, 8, 1), (128, 32, 8, 1), (128, 128, 8, 1), (32, 32, 4, 1), (32, 32, 4, 2), (32, 16, 4, 1), (64, 16, 4, 1), (64, 64, 8, 1)]


DENSE = True
def use(D, **t): lh._TILES[D] = {"x": dict(t, dense = DENSE)}; lh._TILE_CLASS[0] = "x"


for name, H, KV, D, L, W in SHAPES:
    if D not in widths: continue
    row = r["rows"][name] = {"H": H, "KV": KV, "D": D, "L": L, "W": W}
    try:
        dt = torch.bfloat16; g = torch.Generator(device = dev).manual_seed(0)
        f = lambda h: torch.randn(1, L, h, D, device = dev, generator = g).to(dt).transpose(1, 2)   # strided as the model hands it over
        q, k, v, do = f(H), f(KV), f(KV), f(H); s = D ** -0.5
        hi = torch.arange(L, device = dev, dtype = torch.int32)[None]; lo = torch.zeros_like(hi) if W is None else (hi - W + 1).clamp(min = 0)
        x = [t.clone().requires_grad_() for t in (q, k, v)]; G = H // KV
        j = torch.arange(L, device = dev); mask = ((j[None] <= j[:, None]) & (j[None] >= lo[0][:, None]))[None, None]
        kw = {"attn_mask": mask} if D > 128 else {"is_causal": True}
        def today():
            a, b, c = x[0].contiguous(), *(t.repeat_interleave(G, 1).contiguous() for t in x[1:])
            return F.scaled_dot_product_attention(a, b, c, **kw)
        try:
            with torch.no_grad(): row["today_fwd"] = timed(today)
            row["today"] = timed(lambda: torch.autograd.grad(today(), x, do))
        except Exception as e: row["today_error"] = str(e)[:200]
        save(); base = (32, 32, 4, 1); use(D, fwd = base, dq = base, dkdv = base); o, lse = lh._fwd_impl(q, k, v, lo, hi, s); got = {}
        for kind, cs in (("fwd", FW), ("dq", BW), ("dkdv", BW), ("dk", BW), ("dv", BW)):
            for c in cs:
                t = {"fwd": base, "dq": base, **({"dk": base, "dv": base} if kind in ("dk", "dv") else {"dkdv": base})}; t[kind] = c
                try:
                    use(D, **t)
                    us = timed((lambda: lh._fwd_impl(q, k, v, lo, hi, s)) if kind == "fwd" else (lambda: lh._bwd_impl(do, q, k, v, o, lse, lo, hi, s)), 0.02, 3)
                    if lh._TILE_CLASS[0] is None: raise RuntimeError("tile does not fit")
                    got[kind, c] = us
                except Exception as e: r["errors"].append([name, kind, c, str(e)[:160]])
            row["sweep"] = {f"{a} {b}": u for (a, b), u in got.items()}; save()
        pick = {a: min((u, c) for (b, c), u in got.items() if b == a) for a in ("fwd", "dq", "dkdv", "dk", "dv")}
        b0 = got["dk", base]
        t = {"fwd": pick["fwd"][1], "dq": pick["dq"][1]}
        one, two = dict(t, dkdv = pick["dkdv"][1]), dict(t, dk = pick["dk"][1], dv = pick["dv"][1]); cand = {}
        for n, u in (("one", one), ("two", two)): use(D, **u); cand[n] = timed(lambda: lh._bwd_impl(do, q, k, v, o, lse, lo, hi, s))
        use(D, **(one if cand["one"] <= cand["two"] else two)); row["tiles"] = str(lh._TILES[D]["x"]); row["bwd_one_two"] = cand
        run = lambda: lh.large_head_attention(*x, lo, hi, s).transpose(1, 2)
        with torch.no_grad(): row["ours_fwd"] = timed(run)
        row["ours"] = timed(lambda: torch.autograd.grad(run(), x, do))
        DENSE = False; use(D, **(one if cand["one"] <= cand["two"] else two)); row["ours_strided"] = timed(lambda: torch.autograd.grad(run(), x, do)); DENSE = True; use(D, **(one if cand["one"] <= cand["two"] else two))
        xf = [t.detach().float().requires_grad_() for t in x]; a = xf[0] @ xf[1].repeat_interleave(G, 1).transpose(-1, -2) * s
        ref = a.masked_fill(~mask, float("-inf")).softmax(-1) @ xf[2].repeat_interleave(G, 1); refs = [ref.detach(), *torch.autograd.grad(ref, xf, do.float())]
        for n, fn in (("ours_err", run), ("today_err", today)):
            try: y = fn(); row[n] = [round(((a.float() - b).norm() / b.norm()).item(), 5) for a, b in zip((y.detach(), *torch.autograd.grad(y, x, do)), refs)]
            except Exception as e: row[n] = str(e)[:150]
        one_ = 2 * D * H * (mask.sum().item()); row["fwd_tflops"], row["bwd_tflops"] = round(2 * one_ / row["ours_fwd"] / 1e6, 1), round(7 * one_ / max(row["ours"] - row["ours_fwd"], 1) / 1e6, 1)
    except Exception as e: row["error"] = f"{type(e).__name__}: {str(e)[:300]}"; traceback.print_exc()
    print(name, {k: v for k, v in row.items() if k != "sweep"}, round(time.time() - T0), "s", flush = True); save()
print("BWD done", flush = True)
