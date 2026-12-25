"""Real Q / K / V of a training step: our Radeon kernel and torch's attention per document against float64 math. argv: OUT cell-args...
err = relative error, bias = part of the error along the true output (a too large or too small result), for the output and dQ / dK / dV."""
import json, os, runpy, sys
out, *cell = sys.argv[1:]
import unsloth, torch
try: from unsloth.kernels import rocm_attention as RA
except ImportError: json.dump({"ok": True, "skipped": "this tree has no own kernel"}, open(out, "w")); print("SKIP"); sys.exit(0)
F = torch.nn.functional; own = RA.rocm_tiled_attention; ROWS = []; LIMIT = int(os.environ.get("REAL_CALLS", "140")); busy = [False]


def stats(a, r):
    a, r = a.double(), r.double(); d = a - r
    return [(d.norm() / r.norm()).item(), ((d * r).sum() / (r * r).sum()).item()]


def look(Q, K, V, *, cu_seqlens = None, attention_mask = None, sliding_window = None, scale = None):
    if not busy[0] and len(ROWS) < LIMIT and attention_mask is None and sliding_window is None and Q.dtype is torch.bfloat16:
        busy[0] = True
        try:
            T = Q.shape[2]; cu = [0, T] if cu_seqlens is None else [int(c) for c in cu_seqlens.tolist()]; n = Q.shape[1] // K.shape[1]
            with torch.inference_mode(False), torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
                q, k, v = (x.detach().clone().requires_grad_() for x in (Q, K, V)); g = torch.randn(Q.shape[0], T, Q.shape[1], Q.shape[3], device = Q.device, dtype = Q.dtype, generator = torch.Generator(Q.device).manual_seed(len(ROWS)))
                o = own(q, k, v, cu_seqlens = cu_seqlens, scale = scale); res = {}
                if o is not None:
                    res["ours"] = (o.detach(), *torch.autograd.grad(o, (q, k, v), g))
                    def docs(qq, kk, vv, math):
                        z = []
                        for a, b in zip(cu[:-1], cu[1:]):
                            if b <= a: continue
                            x, y, w = qq[:, :, a:b], kk[:, :, a:b].repeat_interleave(n, 1), vv[:, :, a:b].repeat_interleave(n, 1)
                            if math: s = (x @ y.transpose(-1, -2)) * (scale or x.shape[-1] ** -0.5); z.append(F.softmax(s.masked_fill(torch.ones(b - a, b - a, device = s.device, dtype = torch.bool).triu(1), float("-inf")), -1) @ w)
                            else: z.append(F.scaled_dot_product_attention(x, y, w, is_causal = True, scale = scale))
                        return torch.cat(z, 2).transpose(1, 2)
                    t = docs(q, k, v, False); res["torch"] = (t.detach(), *torch.autograd.grad(t, (q, k, v), g))
                    qf, kf, vf = (x.detach().double().requires_grad_() for x in (Q, K, V)); r = docs(qf, kf, vf, True); ref = (r.detach(), *torch.autograd.grad(r, (qf, kf, vf), g.double())); e = cu[-1]
                    cut = lambda i, x: x[:, :e] if i == 0 else x[:, :, :e]
                    ROWS.append({"T": T, "docs": len(cu) - 1, "grad": bool(Q.requires_grad), **{m: [stats(cut(i, a), cut(i, b)) for i, (a, b) in enumerate(zip(res[m], ref))] for m in res}})
        finally: busy[0] = False
    return own(Q, K, V, cu_seqlens = cu_seqlens, attention_mask = attention_mask, sliding_window = sliding_window, scale = scale)


RA.rocm_tiled_attention = look; P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "amdt_cell.py"); sys.argv = [P, "--out", out + ".cell.json", *cell]; code = 0
def leave(c): raise SystemExit(c)   # the cell ends with os._exit, which would skip the summary


os._exit = leave
try:
    if os.environ.get("REAL_SELFTEST"):   # CPU: the arithmetic of this probe, with torch's math in the kernel's place
        def own(q, k, v, *, cu_seqlens = None, scale = None, **kw):
            c = cu_seqlens.tolist(); n = q.shape[1] // k.shape[1]
            return torch.cat([F.scaled_dot_product_attention(q[:, :, a:b], k[:, :, a:b].repeat_interleave(n, 1), v[:, :, a:b].repeat_interleave(n, 1), is_causal = True, scale = scale) for a, b in zip(c, c[1:])], 2).transpose(1, 2)
        x = lambda h: torch.randn(1, h, 90, 128).bfloat16()
        for _ in range(3): look(x(4), x(2), x(2), cu_seqlens = torch.tensor([0, 50, 90]))
        raise SystemExit(0)
    runpy.run_path(P, run_name = "__main__")
except SystemExit as e: code = e.code or 0
S = {}
for m in ("ours", "torch"):
    S[m] = {n: {"err": sum(r[m][i][0] for r in ROWS) / max(1, len(ROWS)), "worst": max((r[m][i][0] for r in ROWS), default = 0), "bias": sum(r[m][i][1] for r in ROWS) / max(1, len(ROWS))} for i, n in enumerate(("out", "dQ", "dK", "dV"))}
    print("REAL", m, len(ROWS), S[m], flush = True)
json.dump({"ok": bool(ROWS), "calls": len(ROWS), "mean": S, "rows": ROWS}, open(out, "w")); sys.exit(0 if ROWS else 1)
