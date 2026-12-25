"""Our RMS norm backward after different things, no model. Is a wrong row wrong because its inputs changed in memory, because it was overwritten, or because the kernel read / computed one number wrong?
argv: OUT ROUNDS [CASES,..] [--cpu]; STRESS=1 keeps a second process busy on the card."""
import json, os, subprocess, sys, time
CPU = "--cpu" in sys.argv; A_ = [x for x in sys.argv[1:] if x != "--cpu"]
if CPU: import cpu_shim
import unsloth, torch, unsloth_zoo
from unsloth_zoo.fused_losses import unsloth_fused_ce_loss
out, N, only = A_[0], int(A_[1]), set(A_[2].split(",")) if len(A_) > 2 else None
dev = "cpu" if CPU else "cuda"; V, R = (1000, 90) if CPU else (151936, 1484); g = torch.Generator(dev).manual_seed(1); sync = (lambda: None) if CPU else torch.cuda.synchronize; rn = lambda *s: torch.randn(*s, device = dev, generator = g)
stress = subprocess.Popen([sys.executable, "-c", "import torch\na = torch.randn(4096, 4096, device = 'cuda').half(); b = a.clone()\nwhile True:\n  for _ in range(50): c = a @ b\n  torch.cuda.synchronize()"]) if os.environ.get("STRESS") and not CPU else None
W = (rn(V, 1024) * 0.02).to(torch.bfloat16); H = (rn(1, R, 1024) * 3).to(torch.bfloat16); L = torch.randint(0, V, (1, R), device = dev, generator = g); G = (rn(1, R, 1024) * 1e-5).to(torch.bfloat16); w = (rn(1024) * 0.2 + 1).to(torch.bfloat16)
if CPU: ours = lambda x: w * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim = True) + 1e-6)).to(x.dtype)
else:
    from unsloth.kernels.rms_layernorm import Fast_RMS_Layernorm as F; ours = lambda x: F.apply(x, w, 1e-6)
def torch_norm(x): d = x.dtype; x = x.to(torch.float32); return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + 1e-6)).to(d)
fused = lambda h: unsloth_fused_ce_loss(None, h, W, None, L); eager = lambda h: unsloth_fused_ce_loss(None, h, W, None, L, torch_compile = False); plain = lambda h: torch.nn.functional.cross_entropy((h.view(-1, 1024) @ W.T).float()[:-1], L.view(-1)[1:]); mm = lambda h: (h.view(-1, 1024) @ W.T)[0, :4].float().sum()
def event(): e = torch.cuda.Event(); e.record(); e.wait()
def tiny(): torch.zeros(1, device = dev).add_(1)
def nap(): sync(); time.sleep(0.005)
def go(norm, loss, between):
    x = H.clone().requires_grad_(True); y = norm(x); z = y.detach().requires_grad_(True); o = {}
    keep = [t for t in getattr(y.grad_fn, "saved_tensors", ()) if t is not None] if norm is ours and not CPU else []
    if loss is not None:
        l = loss(z)
        if l.requires_grad: l.backward(); o["loss_grad"] = z.grad
    if between: between()
    y.backward(G); o["norm_grad"] = x.grad; o["norm"] = y.detach(); o.update({f"saved{i}": t for i, t in enumerate(keep)}); return o
nog = lambda f: (lambda h: f(h.detach()))
cases = {"fused": (ours, fused, None), "fused_sync": (ours, fused, sync), "fused_event": (ours, fused, None if CPU else event), "fused_tiny": (ours, fused, tiny), "fused_pause": (ours, fused, nap), "fused_torchnorm": (torch_norm, fused, None), "plainloss": (ours, plain, None), "eagerfused": (ours, eager, None), "matmul": (ours, nog(mm), None), "nothing": (ours, None, None)}


def explain(got, ref, x):   # a bad row as a * (dY * w) + b * normed: tiny residual = right inputs, one wrong number per row; large = foreign data
    q = []; bad = (got != ref).view(R, -1).any(-1).nonzero().flatten().tolist()
    for r in bad[:40]:
        A = torch.stack([(G.view(R, -1)[r].float() * w.float()), x.view(R, -1)[r].float()], 1).double().cpu(); b = got.view(R, -1)[r].double().cpu()
        if not torch.isfinite(b).all(): q.append([r, "inf"]); continue
        s = torch.linalg.lstsq(A, b[:, None]).solution; q.append([r, float(s[0]), float(s[1]), round(float((A @ s - b[:, None]).norm() / b.norm().clamp_min(1e-30)), 4)])
    r = bad[0] if bad else 0; ok = ref.view(R, -1)[r].double().cpu(); A = torch.stack([(G.view(R, -1)[r].float() * w.float()), x.view(R, -1)[r].float()], 1).double().cpu(); s = torch.linalg.lstsq(A, ok[:, None]).solution
    return {"rows": bad, "fit_a_b_residual": q[:20], "right_row_fit": [float(s[0]), float(s[1]), round(float((A @ s - ok[:, None]).norm() / ok.norm()), 4)]}


res = {"ok": False, "stress": bool(stress)}
if not CPU and not only:   # which freed blocks of the loss come back as buffers of the norm's backward
    go(ours, fused, None); torch.cuda.memory._record_memory_history(max_entries = 20000); o = go(ours, fused, None); s = torch.cuda.memory._snapshot(); torch.cuda.memory._record_memory_history(enabled = None); tr = [t for d in s["device_traces"] for t in d]; res["reuse"] = {}
    for n, t in o.items():
        a, b = t.data_ptr(), t.data_ptr() + t.numel() * t.element_size(); hit = [(i, e["action"], e["size"], e["addr"] - a) for i, e in enumerate(tr) if e["action"] in ("alloc", "free_completed", "free_requested") and e["addr"] < b and e["addr"] + e["size"] > a]; res["reuse"][n] = hit[-8:]
    print("AFTER reuse", len(tr), res["reuse"], flush = True); del o, s, tr
for k, (norm, loss, between) in cases.items():
    if only and k not in only: continue
    try:
        f = lambda: go(norm, loss, between); first = [f() for _ in range(9)]; ref = {n: max((a[n] for a in first), key = lambda t: sum(torch.equal(t, b[n]) for b in first)).clone() for n in first[0]}; del first
        bad = {n: 0 for n in ref}; show = []; t = time.time(); flags, hold = [], []
        for i in range(N):
            o = f(); flags.append(torch.stack([(o[n] != ref[n]).any() for n in ref])); hold.append(o)
            if len(hold) == 8:   # one look per 8 rounds: the rounds themselves stay free of extra waits
                m = torch.stack(flags).tolist()
                for q, h in zip(m, hold):
                    for n, z in zip(ref, q): bad[n] += z
                    if any(q) and len(show) < 12: show.append({"round": i, "wrong": [n for n, z in zip(ref, q) if z], **(explain(h["norm_grad"], ref["norm_grad"], H) if q[list(ref).index("norm_grad")] else {})})
                flags, hold = [], []
        res[k] = {"rounds": N // 8 * 8, "wrong": bad, "ms": round((time.time() - t) / N * 1e3, 2), "events": show}
    except Exception as e: res[k] = {"error": repr(e)[:400]}
    print("AFTER", k, json.dumps(res[k])[:1800], flush = True); json.dump(res, open(out, "w"), indent = 1)
if stress: stress.kill()
res["ok"] = True; json.dump(res, open(out, "w"), indent = 1); print("AFTER done", flush = True)
