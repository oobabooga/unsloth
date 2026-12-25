#!/usr/bin/env python3
"""Interleaved timing of the two LoRA orders in ONE process (head tree): same weights, same card."""
import argparse, json, os, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
obs = {"r": {}}
if a.state != "head": obs["_skipped"] = ["only head has both orders"]
else:
    import unsloth, torch
    from unsloth.kernels import utils as U, fast_lora as FL, nvfp4 as NV
    from unsloth.models import mxfp4_compressed_linear as MX
    obs["tree"] = unsloth.__file__
    P = lambda t: torch.nn.Parameter(t.cuda(), requires_grad=False)
    g = torch.Generator().manual_seed(3)
    def mk(fmt, N, K):
        p = P(torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, generator=g))
        if fmt == "mxfp4": return p, MX.Mxfp4PackedState(p, P(torch.randint(118, 122, (N, K // 32), dtype=torch.uint8, generator=g)), torch.bfloat16)
        st = U.NVFP4QuantState(P(torch.rand(N, K // 16, generator=g) + .5), P(torch.tensor([64.])), (N, K))
        return p, st
    def med(v): v = sorted(v); return v[len(v) // 2]
    for fmt in ("mxfp4", "nvfp4", "bf16"):
        for N, K in ((2048, 2048), (3072, 1024), (1024, 3072)):
            W, st = mk("nvfp4" if fmt == "bf16" else fmt, N, K)
            if fmt == "bf16": W, st = P(NV.nvfp4_dequantize(W, st.scale, st.global_scale).float().cpu().bfloat16()), None
            A = torch.nn.Parameter(torch.randn(16, K, generator=g).cuda().bfloat16()); B = torch.nn.Parameter((torch.randn(N, 16, generator=g) * 1e-3).cuda().bfloat16())
            for M in (256, 1024, 4096):
                x = torch.randn(1, M, K, generator=g).cuda().bfloat16(); dy = torch.randn(1, M, N, generator=g).cuda().bfloat16()
                def step():
                    X = x.clone().requires_grad_(); y = FL._apply(FL.LoRA_W, X, W, st, A, B, 1.0); torch.autograd.grad(y, (X, A, B), dy)
                T = {True: [], False: []}
                for r in range(12):
                    for on in ((False, True, True, False) if r % 2 else (True, False, False, True)):
                        U.LORA_FUSED_PASSES = on
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        for _ in range(12): step()
                        torch.cuda.synchronize()
                        if r > 1: T[on].append((time.perf_counter() - t0) / 12 * 1e6)
                U.LORA_FUSED_PASSES = True
                o, n = T[False], T[True]
                q = lambda v: [round(sorted(v)[len(v) // 4]), round(sorted(v)[3 * len(v) // 4])]
                obs["r"][f"{fmt} {N}x{K} M{M}"] = dict(old=round(med(o)), new=round(med(n)), ratio=round(med(n) / med(o), 3), old_iqr=q(o), new_iqr=q(n))
                print(fmt, N, K, M, obs["r"][f"{fmt} {N}x{K} M{M}"], file=sys.stderr, flush=True)
if a.out: a.out.write_text(json.dumps(obs, indent=1))
