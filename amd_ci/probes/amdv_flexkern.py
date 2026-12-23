#!/usr/bin/env python3
"""flex_attention forward + backward on random tensors of a given head layout, one process per arm: gradients against
float32 SDPA (math kernel), compile time, run time, and what the backend put on the scratch stack."""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--heads", default = "8,4")
ap.add_argument("--head-dim", type = int, default = 256)
ap.add_argument("--batch", type = int, default = 2)
ap.add_argument("--lens", required = True)
ap.add_argument("--opts", default = "{}")
ap.add_argument("--window", type = int, default = 0)
ap.add_argument("--code", action = "store_true", help = "print the generated code")
ap.add_argument("--dry", action = "store_true")
a = ap.parse_args()
if a.code:
    os.environ["TORCH_LOGS"] = "output_code"
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

if a.dry:
    import torch.nn.attention.flex_attention as _fa
    _fa._validate_device = lambda *x, **k: None
dev = "cpu" if a.dry else "cuda"
sync = (lambda: None) if a.dry else torch.cuda.synchronize
HQ, HK = map(int, a.heads.split(","))
D, B = a.head_dim, a.batch
opts = json.loads(a.opts)
flex = flex_attention if a.dry else torch.compile(flex_attention, dynamic = False)
cache = Path(os.environ.get("TRITON_CACHE_DIR", "."))
seen = set()


def scratch():
    """Per new flex kernel: private bytes per work item and register spills, from the .amdgcn metadata."""
    out = []
    for f in cache.rglob("*.amdgcn"):
        if str(f) in seen:
            continue
        seen.add(str(f))
        t = f.read_text(encoding = "utf-8", errors = "replace")
        g = lambda k: [int(x) for x in re.findall(r"\." + k + r":\s*(\d+)", t)]
        n = re.findall(r"\.name:\s*(\S*flex\S*)", t)
        if n:
            out.append({"k": n[0][:60], "private": g("private_segment_fixed_size"), "lds": g("group_segment_fixed_size"),
                        "vspill": g("vgpr_spill_count"), "sspill": g("sgpr_spill_count"), "vgpr": g("vgpr_count")})
    return out


def tensors(L, dtype):
    g = torch.Generator().manual_seed(L)
    mk = lambda h: torch.randn(B, L, h, D, generator = g)
    q, k = (F.normalize(mk(h), dim = -1) * D ** 0.5 for h in (HQ, HK))
    v, go = mk(HK), torch.randn(B, HQ, L, D, generator = g) * 1e-2
    leaf = [t.to(dev, dtype).requires_grad_() for t in (q, k, v)]
    return leaf, [t.transpose(1, 2) for t in leaf], go.to(dev, dtype)


def rel(x, y):
    x, y = x.float(), y.float()
    if not torch.isfinite(x).all():
        return f"nonfinite {int((~torch.isfinite(x)).sum())} rows {(~torch.isfinite(x)).flatten(1).any(1).tolist()}"
    return round(float((x - y).norm() / y.norm()), 5)


res = {"torch": torch.__version__, "hip": torch.version.hip, "opts": opts, "lens": {}}
dt = torch.float32 if a.dry else torch.bfloat16
for L in map(int, a.lens.split(",")):
    r = res["lens"][str(L)] = {"stage": "ref"}
    save = lambda: Path(a.out).write_text(json.dumps(res, indent = 1), encoding = "utf-8")
    save()
    # rows of different length, padded on the right, as a chat batch is; causal, optionally a sliding window
    pad = torch.tensor([L - (i * L) // 3 for i in range(B)], device = dev)
    doc = (torch.arange(L, device = dev)[None] < pad[:, None]).long() * 2 - 1

    def mask_mod(b, h, i, j):
        m = (i >= j) & (doc[b, j] > 0)
        return m & (i - j < a.window) if a.window else m
    ii = torch.arange(L, device = dev)
    dense = (ii[:, None] >= ii[None]) & (doc > 0)[:, None, None, :]
    if a.window:
        dense &= (ii[:, None] - ii[None]) < a.window
    G = HQ // HK

    def sdpa(dtype, backend):
        leaf, (q, k, v), go = tensors(L, dtype)
        with sdpa_kernel(backend):
            o = F.scaled_dot_product_attention(q, k.repeat_interleave(G, 1), v.repeat_interleave(G, 1), attn_mask = dense)
        return o, torch.autograd.grad(o, leaf, go)
    o0, g0 = sdpa(torch.float32, SDPBackend.MATH)
    o0, g0 = o0.detach().cpu(), [t.cpu() for t in g0]
    if not a.dry:
        t = []
        for _ in range(6):
            sync(); s = time.perf_counter()
            sdpa(dt, SDPBackend.EFFICIENT_ATTENTION); sync()
            t.append(time.perf_counter() - s)
        r["sdpa_ms"] = round(sorted(t[1:])[2] * 1e3, 2)
    r["stage"] = "flex"
    save()
    bm = create_block_mask(mask_mod, B, None, L, L, device = dev)
    kw = dict(block_mask = bm, enable_gqa = G > 1, scale = D ** -0.5, return_lse = True)
    if opts.get("kernel", True) and not a.dry:
        kw["kernel_options"] = {"FORCE_USE_FLEX_ATTENTION": True, **opts}

    def run():
        leaf, (q, k, v), go = tensors(L, dt)
        o, lse = flex(q, k, v, lambda score, b, h, i, j: score, **kw) if a.dry else flex(q, k, v, **kw)
        return o, torch.autograd.grad(o, leaf, go), lse
    s = time.perf_counter()
    o, g, lse = run()
    sync()
    r["first_s"] = round(time.perf_counter() - s, 2)
    r["lse_stride"] = list(lse.stride())
    r["fwd"], (r["dq"], r["dk"], r["dv"]) = rel(o.detach().cpu(), o0), [rel(x.cpu(), y) for x, y in zip(g, g0)]
    t = []
    for _ in range(6):
        sync(); s = time.perf_counter()
        o, g, _ = run(); sync()
        t.append(time.perf_counter() - s)
    r["flex_ms"] = round(sorted(t[1:])[2] * 1e3, 2)
    r["dk_again"] = rel(g[1].cpu(), g0[1])
    r["scratch"] = scratch()
    r["stage"] = "ok"
    save()
    print(L, r, flush = True)
