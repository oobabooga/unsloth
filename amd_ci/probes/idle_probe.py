"""Unsloth's fused loss after an idle gap: which gap, which warm-up, which HSA setting makes its gradient wrong, and HOW wrong. argv: OUT ROUNDS CASE[,CASE..] [--cpu]   (HSA settings come from the environment of the process)
A round, as in after_loss.py's case fused_pause: norm forward, loss, loss backward, GAP, norm backward."""
import json, os, sys, time
CPU = "--cpu" in sys.argv; A_ = [x for x in sys.argv[1:] if x != "--cpu"]
if CPU: import cpu_shim
import unsloth, torch, unsloth_zoo
from unsloth_zoo.fused_losses import unsloth_fused_ce_loss
DT = getattr(torch, os.environ.get("DT", "bfloat16")); out, N, only = A_[0], int(A_[1]), A_[2].split(","); dev = "cpu" if CPU else "cuda"; V, R = (1000, 90) if CPU else (151936, 1484); g = torch.Generator(dev).manual_seed(1); rn = lambda *s: torch.randn(*s, device = dev, generator = g); sync = (lambda: None) if CPU else torch.cuda.synchronize
W = (rn(V, 1024) * 0.02).to(DT); H = (rn(1, R, 1024) * 3).to(DT); L = torch.randint(0, V, (1, R), device = dev, generator = g); G = (rn(1, R, 1024) * 1e-5).to(DT); w = (rn(1024) * 0.2 + 1).to(DT); small = rn(1024, 1024).to(DT); big = rn(4096, 4096).to(DT)
if CPU: ours = lambda x: w * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim = True) + 1e-6)).to(x.dtype)
else:
    from unsloth.kernels.rms_layernorm import Fast_RMS_Layernorm as F; ours = lambda x: F.apply(x, w, 1e-6)
loss = lambda h, c = True: unsloth_fused_ce_loss(None, h, W, None, L, torch_compile = c)
def nap(s): sync(); time.sleep(s)
def busy(s):
    sync(); t = time.perf_counter()
    while time.perf_counter() - t < s: [small @ small for _ in range(4)]; sync()
def warm(): nap(0.005); [big @ big for _ in range(3)]   # clocks up again, no spilling kernel
gaps = {"none": lambda: None, "gap5": lambda: nap(0.005), "gap1": lambda: nap(0.001), "gap20": lambda: nap(0.02), "busy5": lambda: busy(0.005), "gap5_matmul": warm, "gap5_twice": lambda: nap(0.005), "gap5_eager": lambda: nap(0.005)}


def go(k):
    x = H.clone().requires_grad_(True); y = ours(x); o = {}
    for i in range(2 if k == "gap5_twice" else 1):
        z = y.detach().clone().requires_grad_(True) if i else y.detach().requires_grad_(True); l = loss(z, k != "gap5_eager"); l.backward(); o[f"loss{i + 1}"], o[f"loss_grad{i + 1}"] = l.detach().view(1, 1), z.grad.view(R, -1)
    gaps[k](); y.backward(G); o["norm_grad"] = x.grad.view(R, -1); return o


def how(a, r):
    d = (a != r) | (a.isnan() != r.isnan()); i = d.nonzero(); rows = d.any(1).nonzero().flatten().tolist(); a_, r_ = a[d].double(), r[d].double(); q = (a_ / r_).abs(); e = (a.double() - r.double()).norm() / r.double().norm()
    return {"wrong": int(d.sum()), "of": a.numel(), "rows": len(rows), "row_list": rows[:70], "cols": int(d.any(0).sum()), "not_finite": int((~a_.isfinite()).sum()), "ratio_median": float("%.4g" % q.nanmedian()), "ratio_max": float("%.4g" % q.nan_to_num(0, 0, 0).max()), "rel_error": float("%.3g" % e), "col_list": sorted(set(i[:, 1].tolist()))[:40], "first": [[*i[j].tolist(), float(a_[j]), float(r_[j])] for j in range(min(60, len(i)))]}


res = {"ok": False, "env": {k: v for k, v in os.environ.items() if k.startswith(("HSA_", "GPU_", "HIP_"))}, "cases": {}}
for k in only:
    first = [go(k) for _ in range(9)]; ref = {n: max((a[n] for a in first), key = lambda t: sum(torch.equal(t, b[n]) for b in first)).clone() for n in first[0]}; del first; bad = {n: 0 for n in ref}; show, flags, hold, t = [], [], [], time.time()
    for i in range(N):
        o = go(k); flags.append(torch.stack([(o[n] != ref[n]).any() for n in ref])); hold.append(o)
        if len(hold) == 8:
            for q, h in zip(torch.stack(flags).tolist(), hold):
                for n, z in zip(ref, q):
                    bad[n] += z
                    if z and len(show) < 40: show.append({"round": i, "what": n, **how(h[n], ref[n])})
            flags, hold = [], []
    res["cases"][k] = {"rounds": N // 8 * 8, "wrong": bad, "ms": round((time.time() - t) / N * 1e3, 2), "events": show}; json.dump(res, open(out, "w"), indent = 1)
    print("IDLE", k, res["env"], "rounds", N // 8 * 8, "wrong", bad, res["cases"][k]["ms"], "ms", flush = True)
    for e in show[:8]: print("   ", json.dumps({**e, "row_list": e["row_list"][:18], "first": e["first"][:3]})[:520], flush = True)
res["ok"] = True; json.dump(res, open(out, "w"), indent = 1); print("IDLE done", flush = True)
