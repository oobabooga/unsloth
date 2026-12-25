"""Attention of one new token (q_len 1): which implementation is fastest, per shape. Fresh K / V each call from a ring, as a model with many layers has. argv: OUT [--cpu]"""
import json, sys, time, torch
from torch.nn.attention import sdpa_kernel, SDPBackend as B
CPU = "--cpu" in sys.argv; dev = "cpu" if CPU else "cuda"; F = torch.nn.functional.scaled_dot_product_attention; sync = (lambda: None) if CPU else torch.cuda.synchronize; res = {"ok": False, "cells": {}}
from rocm_token_attention import token_attention
def matmul(q, k, v, m):   # softmax in float32, products in bfloat16, one row of scores per head
    s = (q @ k.transpose(-1, -2)).float() * (q.shape[-1] ** -0.5)
    if m is not None: s = s.masked_fill(~m, float("-inf"))
    return torch.softmax(s, -1).to(q.dtype) @ v
for name, H, KVH, d in (("gemma-4-E2B", 8, 1, 256), ("gemma-3-1b", 4, 1, 256), ("qwen3-0.6b", 16, 8, 64), ("qwen3-4b", 32, 8, 128)):
    for rows in (1, 4, 8):
        for n in (150, 376, 1024):
            ring = [tuple(torch.randn(rows, h, l, d, device = dev, dtype = torch.bfloat16) for h, l in ((H, 1), (KVH, n), (KVH, n))) for _ in range(4 if CPU else 24)]
            for masked in (False, True):
                m = None
                if masked: m = torch.ones(rows, 1, 1, n, dtype = torch.bool, device = dev); m[:, :, :, :5] = False
                ex = lambda x: x[:, :, None].expand(rows, KVH, H // KVH, n, d).reshape(rows, H, n, d)
                def one(kind, q, k, v):
                    if kind == "matmul": return matmul(q, ex(k), ex(v), m)
                    if kind == "matmul_grouped":   # K and V stay unrepeated: the heads of a group are rows of q
                        s = (q.view(rows, KVH, H // KVH, d) @ k.transpose(-1, -2)).float() * d ** -0.5
                        if m is not None: s = s.masked_fill(~m, float("-inf"))
                        return (torch.softmax(s, -1).to(q.dtype) @ v).view(rows, H, 1, d)
                    if kind.startswith("grouped_f32"):   # scores in float32; "all": the values too
                        s = (q.float().view(rows, KVH, H // KVH, d) @ k.float().transpose(-1, -2)) * d ** -0.5
                        if m is not None: s = s.masked_fill_(~m, float("-inf"))
                        s = torch.softmax(s, -1); return (s @ v.float() if kind.endswith("all") else s.to(q.dtype) @ v).view(rows, H, 1, d).to(q.dtype)
                    if kind.startswith("triton"): bl, w = map(int, kind[6:].split("_")); return token_attention(q, k, v, None if m is None else m[:, 0, 0], d ** -0.5, bl, w)
                    if kind == "gqa": return F(q, k, v, attn_mask = m, enable_gqa = H != KVH)
                    if kind == "default": return F(q, ex(k), ex(v), attn_mask = m)
                    with sdpa_kernel(getattr(B, kind)): return F(q, ex(k), ex(v), attn_mask = m)
                r, ref = {}, None
                q, k, v = (t.double() for t in ring[0]); ref = matmul(q, ex(k), ex(v), m).float() if True else None
                for kind in ("default", "gqa", "EFFICIENT_ATTENTION", "matmul_grouped", "grouped_f32", "grouped_f32_all") + (() if CPU else ("triton16_1", "triton16_2", "triton32_1", "triton32_2", "triton32_4", "triton64_2")):
                    try:
                        for z in ring: o = one(kind, *z)
                        t = []
                        for _ in range(3 if CPU else 7):
                            sync(); a = time.perf_counter()
                            for _ in range(2 if CPU else 6):
                                for z in ring: one(kind, *z)
                            sync(); t.append((time.perf_counter() - a) / (2 if CPU else 6) / len(ring) * 1e6)
                        r[kind] = [round(sorted(t)[len(t) // 2], 1), float("%.2g" % (one(kind, *ring[0]).float() - ref).abs().max()), float("%.2g" % ((one(kind, *ring[0]).float() - ref).norm() / ref.norm()))]
                    except Exception as e: r[kind] = repr(e)[:60]
                res["cells"][f"{name} rows {rows} kv {n} mask {masked}"] = r; print("ATTN1", name, "rows", rows, "kv", n, "mask", masked, r, flush = True); json.dump(res, open(sys.argv[1], "w"), indent = 1)
res["ok"] = True; json.dump(res, open(sys.argv[1], "w"), indent = 1)
