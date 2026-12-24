#!/usr/bin/env python3
"""attn.py OUT: the attention kernels of a MiniMax-H3 video block alone (1, rows, 56 heads, 128) in bf16: ms per call and error against double precision on 256 query rows, 16-bit (Studio's default dispatch) against INT8, at the row counts of real clips."""
import json, os, sys, time
sys.path.insert(0, os.environ["R22Q_BACKEND"])
import torch
from core.inference import diffusion_int8_attention as I8
from core.inference import video_minimax_h3_attn as A
out = sys.argv[1]; dev = torch.device("cuda:0"); bf = torch.bfloat16; H, D = 56, 128; R = {"card": I8._gfx_arch(0), "rows": []}
def mk(n, seed):
    g = torch.Generator(device = dev).manual_seed(seed); f = lambda s = (1, n, H, D): torch.randn(s, generator = g, device = dev)
    q = (f() * 1.6).to(bf); k = (f() * 1.6 + 0.4 * f((1, 1, H, D))).to(bf); v = (f() * (0.5 + torch.rand((1, 1, H, D), generator = g, device = dev)) + 0.5 * f((1, 1, H, D))).to(bf); return q, k, v
def exact(q, k, v, idx):
    o = []
    for h in range(H):
        a = (q[0, idx, h].double() @ k[0, :, h].double().T) / D ** 0.5; o.append(torch.softmax(a, -1) @ v[0, :, h].double()); del a
    return torch.stack(o, 1)
def err(x, ref): x = x.double(); return {"rel_l1": round(float((x - ref).abs().mean() / ref.abs().mean()), 6), "cos": round(float(torch.nn.functional.cosine_similarity(x.flatten(), ref.flatten(), dim = 0)), 7)}
def ms(f, reps):
    t = []
    for i in range(reps + 1):
        torch.cuda.synchronize(); s = time.perf_counter(); o = f(); torch.cuda.synchronize(); t.append((time.perf_counter() - s) * 1e3)
    return o, sorted(t[1:])[reps // 2], t
with torch.no_grad():
    c = I8.verdict(dev, bf, 56, 128, timed = False, impl_only = "triton"); R["verdict"] = {k: c.get(k) for k in ("ok", "impl")}; R["long"] = (c.get("long") or {}).get("ok"); print("VERDICT", R["verdict"], R["long"], flush = True)
    for n in [int(x) for x in os.environ.get("R22Q_ROWS", "15431,27000,41000,58815,102213").split(",")]:
        torch.cuda.empty_cache(); q, k, v = mk(n, n); idx = torch.linspace(0, n - 1, 256, device = dev).long(); reps = 3 if n < 50000 else 1; x = {"rows": n}; ref = exact(q, k, v, idx)
        for name, f in (("bf16", lambda: A._video_dispatch(q, k, v, None)), ("int8", lambda: I8.int8_attention_impl(q, k, v)), ("bf16_again", lambda: A._video_dispatch(q, k, v, None)), *([("flash", lambda: A._video_dispatch(q, k, v, "flash"))] if n < 50000 else [])):
            torch.cuda.reset_peak_memory_stats(); b = torch.cuda.memory_allocated(); s0 = dict(I8.STATS)
            try: o, t, all_t = ms(f, reps); x[name] = {"ms": round(t, 1), "all": [round(i, 1) for i in all_t], "extra_gb": round((torch.cuda.max_memory_allocated() - b) / 1e9, 2), "finite": bool(torch.isfinite(o).all()), **err(o[0, idx], ref), "int8_calls": I8.STATS["int8"] - s0["int8"]}; del o
            except Exception as e: x[name] = {"error": repr(e)[:300]}
        x["ratio"] = round(x["int8"].get("ms", 0) / x["bf16"].get("ms", 1), 4); R["rows"].append(x); print("ATTN", json.dumps(x), flush = True); open(out, "w").write(json.dumps(R, indent = 1)); del q, k, v, ref
    # beyond any clip: 56 x 310,000 x 128 values pass 2^31, a 32-bit index would show here
    try:
        n = 310000; torch.cuda.empty_cache(); q, k, v = mk(n, 7); q = q[:, :1024].contiguous(); idx = torch.linspace(0, 1023, 128, device = dev).long(); o = I8.int8_attention(q, k, v); R["big"] = {"keys": n, **err(o[0, idx], exact(q, k, v, idx))}
    except Exception as e: R["big"] = {"error": repr(e)[:300]}
    print("BIG", R["big"], flush = True)
L = {x["rows"]: x for x in R["rows"]}; big = [x for n, x in L.items() if n > 20000]; e0 = L[min(L)]["int8"]["rel_l1"]
R["pass"] = bool(all(x["int8"].get("int8_calls") and x["ratio"] <= 0.9 and x["int8"]["finite"] and x["int8"]["rel_l1"] <= 1.05 * e0 for x in big)); open(out, "w").write(json.dumps(R, indent = 1)); print("ATTN_PASS", R["pass"], flush = True); sys.exit(0 if R["pass"] else 1)
