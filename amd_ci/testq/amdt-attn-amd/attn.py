"""Radeon: causal attention, torch's SDPA against unsloth/kernels/large_head_attention.py: sweep of tiles per head size. attn.py OUT.json"""
import json, os, statistics as st, sys, time, itertools
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["TESTQ_OUT"], "attn.json"); sys.argv = sys.argv[:1]
import torch, triton
import torch.nn.functional as F
import importlib.util
root = next(p for p in [*os.environ.get("PYTHONPATH", "").split(os.pathsep), *sys.path] if os.path.isdir(os.path.join(p, "unsloth", "kernels")))
import types; pkg = types.ModuleType("uk"); pkg.__path__ = [os.path.join(root, "unsloth", "kernels")]; sys.modules["uk"] = pkg
import importlib; lh = importlib.import_module("uk.large_head_attention")
D_ = torch.device("cuda", 0); bf = torch.bfloat16; res = []
def scratch(k):
    m = 0
    for v in (k.fn if hasattr(k, "fn") else k).__dict__.get("kernel_cache", {}).values():
        pass
    return m
def once(fn, k):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(k): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / k * 1e3
def med(fn, n = 5):
    fn(); fn(); k = max(1, min(20, int(8 / once(fn, 1)))); return st.median(once(fn, k) for _ in range(n))
FW = [(64, 64, 4, 1), (64, 32, 4, 2), (32, 32, 4, 2), (32, 64, 4, 1), (32, 16, 4, 2), (16, 16, 4, 1), (16, 32, 4, 1), (64, 16, 4, 2), (128, 32, 8, 1), (128, 64, 8, 1), (64, 64, 8, 1), (64, 32, 8, 1), (32, 32, 8, 1)]
DQ = [(32, 32, 4, 1), (64, 32, 4, 1), (32, 16, 4, 1), (16, 16, 4, 1), (16, 32, 4, 1), (64, 16, 4, 1), (64, 64, 4, 1), (64, 32, 8, 1), (32, 32, 8, 1), (64, 64, 8, 1)]
DK = [(64, 32, 4, 1), (32, 32, 4, 1), (16, 32, 4, 1), (16, 16, 4, 1), (32, 16, 4, 1), (16, 64, 4, 1), (32, 64, 4, 1), (64, 64, 4, 1), (32, 32, 8, 1), (16, 32, 8, 1), (64, 32, 8, 1), (64, 64, 8, 1)]
CASES = [(128, 32, 8, 2048), (256, 16, 8, 2048), (64, 16, 4, 2048), (512, 16, 4, 2048)]
lh._TILE_CLASS[0] = "rdna"
def tiles(D, f, q, k): lh._TILES[D]["rdna"] = {"dense": True, "fwd": f, "dq": q, "dkdv": k}
print("CARD", torch.cuda.get_device_name(), triton.__version__, {D: lh._TILES.get(D, {}).get("rdna") for D in (64, 128, 256, 512)}, flush = True)
OLD = {D: lh._TILES.get(D, {}).get("rdna") for D in (64, 128, 256, 512)}; best = {}
def data(D, H, KV, T, B = 1):
    g = torch.Generator(device = D_).manual_seed(0); r = lambda h: torch.randn(B, T, h, D, device = D_, dtype = bf, generator = g).transpose(1, 2)
    return r(H), r(KV), r(KV), torch.randn(B, T, H, D, device = D_, dtype = bf, generator = g).transpose(1, 2)
def sdpa(q, k, v, G): return F.scaled_dot_product_attention(q, k.repeat_interleave(G, 1), v.repeat_interleave(G, 1), is_causal = True)
def torch_times(q, k, v, do, G):
    a, b, c = (x.detach().contiguous().requires_grad_() for x in (q, k, v)); out = sdpa(a, b, c, G); f = med(lambda: sdpa(a.detach(), b.detach(), c.detach(), G))
    return f, med(lambda: torch.autograd.grad(out, (a, b, c), do, retain_graph = True)), out.detach(), torch.autograd.grad(out, (a, b, c), do)
def err(a, b): return round(float((a.float() - b.float()).norm() / b.float().norm()), 5)
for D, H, KV, T in CASES:
    q, k, v, do = data(D, H, KV, T); G = H // KV; tf, tb, ref, gref = torch_times(q, k, v, do, G); lo, hi = lh._dense_intervals(1, T, True, D_); s = D ** -0.5
    qf, kf, vf = (x.float().requires_grad_() for x in (q, k, v)); exact = F.scaled_dot_product_attention(qf, kf.repeat_interleave(G, 1), vf.repeat_interleave(G, 1), is_causal = True); ge = torch.autograd.grad(exact, (qf, kf, vf), do.float()); exact = exact.detach()
    print("TORCH", D, H, KV, T, "fwd", round(tf, 3), "bwd", round(tb, 3), "err", err(ref, exact), [err(a, b) for a, b in zip(gref, ge)], flush = True)
    R = {"fwd": {}, "dq": {}, "dkdv": {}}; f0, q0, k0 = (32, 32, 4, 2), (32, 32, 4, 1), (32, 32, 4, 1)
    def run(kind, t):
        tiles(D, *(t if kind == n else d for n, d in (("fwd", f0), ("dq", q0), ("dkdv", k0)))); lh._TILE_CLASS[0] = "rdna"
        try:
            if kind == "fwd": fn = lambda: lh._fwd_impl(q, k, v, lo, hi, s); o = fn()[0]; e = err(o, exact)
            else: fn = lambda: lh._bwd_impl(do, q, k, v, o0, l0, lo, hi, s); gr = fn(); e = max(err(a, b) for a, b in zip(gr, ge))
            if lh._TILE_CLASS[0] != "rdna": return None, "does not fit"
            return round(med(fn), 3), e
        except Exception as x: return None, str(x)[:80]
    tiles(D, f0, q0, k0); o0, l0 = lh._fwd_impl(q, k, v, lo, hi, s)
    for kind, L in (("fwd", FW), ("dq", DQ), ("dkdv", DK)):
        for t in L:
            R[kind][str(t)] = r = run(kind, t); print("TILE", D, kind, t, *r, flush = True)
    ok = lambda kind: min((r[0], t) for t, r in R[kind].items() if r[0] and isinstance(r[1], float) and r[1] < 0.02)
    try: b = {kd: eval(ok(kd)[1]) for kd in R}
    except ValueError: print('NO TILE', D, flush = True); continue
    b = dict(b); best[D] = b; res.append(dict(D = D, H = H, KV = KV, T = T, torch = (tf, tb), sweep = R, best = b)); json.dump(res, open(OUT, "w")); print("BEST", D, b, "today", OLD[D], flush = True)
    del exact, ge, gref, ref
for D, H, KV, _ in CASES:
    if D not in best: continue
    for B, T in ((1, 256), (1, 512), (1, 1024), (1, 2048), (1, 4096), (2, 2048), (4, 1024), (1, 8192)):
        q, k, v, do = data(D, H, KV, T, B); G = H // KV
        try: tf, tb, ref, gref = torch_times(q, k, v, do, G)
        except torch.OutOfMemoryError: print("OOM", D, B, T); continue
        row = {"torch": (round(tf, 3), round(tb, 3))}
        if B == 1:   # packed documents of about 136 tokens: torch gets the block mask, as transformers builds it
            cut = torch.arange(0, T, 136, device = D_, dtype = torch.int32); rows = torch.arange(T, device = D_, dtype = torch.int32); start = cut[torch.searchsorted(cut, rows, right = True) - 1]
            mask = ((rows[None] <= rows[:, None]) & (rows[None] >= start[:, None]))[None, None]
            a, b_, c = (x.detach().contiguous().requires_grad_() for x in (q, k, v)); f = lambda a, b_, c: F.scaled_dot_product_attention(a, b_.repeat_interleave(G, 1), c.repeat_interleave(G, 1), attn_mask = mask)
            try:
                out = f(a, b_, c); gm = torch.autograd.grad(out, (a, b_, c), do, retain_graph = True); row["torch packed"] = (round(med(lambda: f(a.detach(), b_.detach(), c.detach())), 3), round(med(lambda: torch.autograd.grad(out, (a, b_, c), do, retain_graph = True)), 3))
                lo, hi = start[None].contiguous(), rows[None].contiguous(); tl = best[D]; lh._TILES[D]["rdna"] = {"dense": True, **{x: tl[x] for x in ("fwd", "dq", "dkdv")}}; lh._TILE_CLASS[0] = "rdna"
                o, l = lh._fwd_impl(q, k, v, lo, hi, D ** -0.5); gr = lh._bwd_impl(do, q, k, v, o, l, lo, hi, D ** -0.5)
                row["best packed"] = (round(med(lambda: lh._fwd_impl(q, k, v, lo, hi, D ** -0.5)), 3), round(med(lambda: lh._bwd_impl(do, q, k, v, o, l, lo, hi, D ** -0.5)), 3), err(o, out), max(err(x, y) for x, y in zip(gr, gm)))
                del out, gm, o, l, gr
            except torch.OutOfMemoryError: print("OOM packed", D, T)
        for win in (None, 1024):
            lo, hi = lh._dense_intervals(B, T, True, D_)
            if win and win >= T: continue
            if win: lo = (hi - (win - 1)).clamp_(min = 0).to(torch.int32).contiguous()
            for nm, tl in (("best", best[D]), ("today", OLD[D])):
                if tl is None or (nm == "today" and win): continue
                lh._TILES[D]["rdna"] = {"dense": True, **{x: tl[x] for x in ("fwd", "dq", "dkdv")}}; lh._TILE_CLASS[0] = "rdna"
                o, l = lh._fwd_impl(q, k, v, lo, hi, D ** -0.5); gr = lh._bwd_impl(do, q, k, v, o, l, lo, hi, D ** -0.5)
                row[nm + (" window" if win else "")] = (round(med(lambda: lh._fwd_impl(q, k, v, lo, hi, D ** -0.5)), 3), round(med(lambda: lh._bwd_impl(do, q, k, v, o, l, lo, hi, D ** -0.5)), 3), *(() if win else (err(o, ref), max(err(a, b) for a, b in zip(gr, gref)))))
        res.append(dict(D = D, B = B, T = T, row = row)); json.dump(res, open(OUT, "w")); print("ROWS", D, H, KV, B, T, row, flush = True); del q, k, v, do, ref, gref; torch.cuda.empty_cache()
