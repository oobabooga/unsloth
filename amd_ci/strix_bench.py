"""Time the chunked math SDPA against one math call on a Radeon. Observes only."""
import argparse, json, statistics, sys, time
import torch, torch.nn.functional as F

p = argparse.ArgumentParser(); p.add_argument("--out"); p.add_argument("--rounds", type=int, default=7)
p.add_argument("--lengths", default="1536,2048,4096"); a, _ = p.parse_known_args()
import ast, math, types, urllib.request
from torch import Tensor
SHA = "30e50040e5244752604c064af9c097a7357a88e0"
src = urllib.request.urlopen(f"https://raw.githubusercontent.com/unslothai/unsloth/{SHA}/unsloth/utils/attention_dispatch.py").read().decode()
want = {"_original_checkpoint", "_sdpa_rows", "_math_sdpa_rows", "_rocm_chunked_math_sdpa", "_torch_checkpoint", "_ROCM_MATH_SCORES_BUDGET", "_SDPA_POSITIONAL", "_SDPA_ARG_NAMES"}
tree = ast.parse(src)
tree.body = [n for n in tree.body if getattr(n, "name", None) in want or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in want)]
ad = types.ModuleType("ad"); ad.__file__ = SHA
from torch.nn.attention import sdpa_kernel as _k, SDPBackend as _B
ad.__dict__.update(torch=torch, F=F, math=math, Tensor=Tensor, _sdpa_kernel=_k, _CUDNN_FREE_BACKENDS={4: [_B.MATH]})
exec(compile(tree, "attention_dispatch.py", "exec"), ad.__dict__)
assert want <= set(ad.__dict__), want - set(ad.__dict__)
from torch.nn.attention import sdpa_kernel, SDPBackend
import torch.utils.checkpoint as tc

raw = F.scaled_dot_product_attention
while getattr(raw, "__wrapped__", None) is not None: raw = raw.__wrapped__
obs = {"torch": torch.__version__, "arch": torch.cuda.get_device_properties(0).gcnArchName, "file": ad.__file__, "rows": []}
if not hasattr(ad, "_rocm_chunked_math_sdpa"):
    obs["chunked"] = False
    sys.exit(1)
obs["chunked"] = True
ckpt = ad._torch_checkpoint

class Manual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, chunk, gqa, q, k, v):
        ctx.save_for_backward(q, k, v); ctx.a = (chunk, gqa)
        kw = {"enable_gqa": True} if gqa else {}
        out = None
        for s in range(0, q.shape[-2], chunk):
            e = min(s + chunk, q.shape[-2])
            o = ad._sdpa_rows(raw, q, k, v, None, True, s, e, kw)
            if out is None: out = o.new_empty((*o.shape[:-2], q.shape[-2], o.shape[-1]))
            out[..., s:e, :] = o
        return out
    @staticmethod
    def backward(ctx, g):
        q, k, v = ctx.saved_tensors; chunk, gqa = ctx.a
        kw = {"enable_gqa": True} if gqa else {}
        dq, dk, dv = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
        for s in range(0, q.shape[-2], chunk):
            e = min(s + chunk, q.shape[-2])
            with torch.enable_grad(), sdpa_kernel([SDPBackend.MATH]):
                qq = q[..., s:e, :].detach().requires_grad_(); kk = k[..., :e, :].detach().requires_grad_(); vv = v[..., :e, :].detach().requires_grad_()
                m = torch.arange(s, e, device=q.device)[:, None] >= torch.arange(e, device=q.device)[None]
                o = raw(qq, kk, vv, attn_mask=m, **kw)
                a_, b_, c_ = torch.autograd.grad(o, (qq, kk, vv), g[..., s:e, :])
            dq[..., s:e, :] = a_; dk[..., :e, :] += b_; dv[..., :e, :] += c_
        return None, None, dq, dk, dv

def one(q, k, v, kw): return raw(q, k, v, is_causal=True, **kw)
def chunked(budget, rng=True):
    def f(q, k, v, kw):
        ad._ROCM_MATH_SCORES_BUDGET = budget << 20
        ad._torch_checkpoint = ckpt if rng else (lambda fn, *x, **y: ckpt(fn, *x, preserve_rng_state=False, **y))
        out = ad._rocm_chunked_math_sdpa(raw, (q, k, v), {"is_causal": True, **kw})
        return one(q, k, v, kw) if out is None else out
    return f
def manual(budget):
    def f(q, k, v, kw):
        rows = q.shape[0] * q.shape[1] * k.shape[-2] * 4
        return Manual.apply(max(1, (budget << 20) // rows), bool(kw), q, k, v)
    return f
arms = {"one": one, "one_again": one, "pr256": chunked(256), "norng256": chunked(256, False), "norng128": chunked(128, False),
        "norng64": chunked(64, False), "norng512": chunked(512, False), "norng1024": chunked(1024, False), "man256": manual(256), "man128": manual(128)}
def sync(): torch.cuda.synchronize(); return time.perf_counter()
for dtype in (torch.float16, torch.bfloat16):
  for heads, kvh, d, gqa in ((32, 8, 128, True), (16, 16, 64, False)):
    for T in map(int, a.lengths.split(",")):
        g = torch.Generator("cuda").manual_seed(0)
        mk = lambda h: torch.randn(1, T, h, d, device="cuda", dtype=dtype, generator=g).transpose(1, 2).contiguous().requires_grad_()
        q, k, v = mk(heads), mk(kvh), mk(kvh); grad = torch.randn_like(q)
        kw = {"enable_gqa": True} if gqa else {}
        res = {n: {"fwd": [], "train": [], "peak": 0} for n in arms}; ref = None; bad = {}
        for r in range(a.rounds + 1):
            names = list(arms); names = names[r % len(names):] + names[:r % len(names)]
            for n in names:
                if n in bad: continue
                try:
                    with sdpa_kernel([SDPBackend.MATH]):
                        torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                        t0 = sync()
                        with torch.no_grad(): o = arms[n](q, k, v, kw)
                        t1 = sync(); del o
                        t2 = sync(); o = arms[n](q, k, v, kw)
                    gr = torch.autograd.grad(o, (q, k, v), grad); t3 = sync()
                    if r:
                        res[n]["fwd"].append(1e3 * (t1 - t0)); res[n]["train"].append(1e3 * (t3 - t2))
                        res[n]["peak"] = max(res[n]["peak"], (torch.cuda.max_memory_allocated() - base) >> 20)
                    if ref is None: ref = [x.detach().float().cpu() for x in (o, *gr)]
                    elif r == 1: res[n]["err"] = max(float((x.detach().float().cpu() - y).abs().max() / y.abs().max()) for x, y in zip((o, *gr), ref))
                    del o, gr
                except torch.cuda.OutOfMemoryError as e: bad[n] = "OOM"; torch.cuda.empty_cache()
        row = {"dtype": str(dtype)[6:], "heads": heads, "kv": kvh, "d": d, "T": T, "arms": {}}
        for n, x in res.items():
            row["arms"][n] = bad.get(n) or {"fwd_ms": round(statistics.median(x["fwd"]), 1), "train_ms": round(statistics.median(x["train"]), 1),
                "spread": [round(min(x["train"]), 1), round(max(x["train"]), 1)], "peak_mib": x["peak"], "err": x.get("err")}
        obs["rows"].append(row)
        print("BENCH", json.dumps({k_: v_ for k_, v_ in row.items() if k_ != "arms"}), flush=True)
        for n, x in row["arms"].items(): print("BENCH   ", n, json.dumps(x), flush=True)
if a.out: json.dump(obs, open(a.out, "w"), indent=1)
