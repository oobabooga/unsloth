#!/usr/bin/env python3
"""Kernel-level check of the Qwen-Image-2.1 eager q/k RMSNorm + RoPE kernel on this GPU, at the Turbo 1024 px shape
(B 1, S 4096 image + 128 text tokens, 32 heads, head_dim 128, bf16):

  stock   diffusers RMSNorm.forward (unpatched), .to(bf16), apply_rotary_emb_qwen(use_real=False)
  tier    the eager tier's compile-safe RMSNorm (F.rms_norm), then the same RoPE (what an eager-tier load runs today)
  kernel  diffusion_qwenimage21_eager._norm_rope (one Triton launch)

Reports bitwise agreement kernel vs stock, max / mean abs error of each against an fp64 reference, and the median
device time per call of each (CUDA events, 50 calls after 10 warm). Writes JSON to --out.

  python micro.py --root STUDIO_BACKEND --out micro.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import traceback
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--seq", type = int, default = 4224)
    ap.add_argument("--heads", type = int, default = 32)
    ap.add_argument("--dim", type = int, default = 128)
    ap.add_argument("--dtype", default = "bfloat16")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.root).resolve()))
    res: dict = {"shape": [1, a.seq, a.heads, a.dim], "dtype": a.dtype}
    out = Path(a.out)
    try:
        import torch
        import torch.nn.functional as F
        import diffusers.models.transformers.transformer_qwenimage21 as mod
        from core.inference import diffusion_qwenimage21_eager as e

        dev = torch.device("cuda", 0)
        dt = getattr(torch, a.dtype)
        res["gpu"] = torch.cuda.get_device_name(0)
        res["hip"] = getattr(torch.version, "hip", None)
        res["fusion"] = e._fusion(dev)
        g = torch.Generator(device = dev).manual_seed(0)
        cases = []
        for scale in (1.0, 8.0, 0.05):
            x = (torch.randn(1, a.seq, a.heads, a.dim, device = dev, generator = g) * scale).to(dt)
            norm = mod.RMSNorm(a.dim, eps = 1e-6).to(dev, dt)
            with torch.no_grad():
                norm.weight.copy_((1 + 0.3 * torch.randn(a.dim, device = dev, generator = g)).to(dt))
            ang = torch.rand(a.seq, a.dim // 2, device = dev, generator = g) * 6.283
            freqs = torch.polar(torch.ones_like(ang), ang)
            rope = mod.apply_rotary_emb_qwen
            stock_fwd = mod.RMSNorm.forward

            def stock():
                return rope(stock_fwd(norm, x).to(x.dtype), freqs, use_real = False)

            def tier():
                return rope(F.rms_norm(x, (a.dim,), norm.weight, norm.eps).to(x.dtype), freqs, use_real = False)

            e.install()
            e._STOCK["rmsnorm_forward"] = stock_fwd

            def kernel():
                return e._norm_rope(x, norm, freqs)

            with torch.inference_mode():
                s, t, k = stock(), tier(), kernel()
                if k is None:
                    res["kernel_none"] = True
                    break
                x64 = x.double()
                r64 = x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim = True) + norm.eps) * norm.weight.double()
                c = torch.view_as_complex(r64.reshape(*r64.shape[:-1], -1, 2).contiguous())
                ref = torch.view_as_real(c * freqs.to(torch.complex128)[None, :, None, :]).flatten(3)
                row = {"scale": scale, "kernel_eq_stock": bool(torch.equal(k, s)),
                       "kernel_vs_stock_mismatch_frac": float((k != s).float().mean()),
                       "tier_eq_stock": bool(torch.equal(t, s)),
                       "tier_vs_stock_mismatch_frac": float((t != s).float().mean())}
                for name, y in (("stock", s), ("tier", t), ("kernel", k)):
                    err = (y.double() - ref).abs()
                    row[f"{name}_max_abs_err"] = float(err.max())
                    row[f"{name}_mean_abs_err"] = float(err.mean())
                if scale == 1.0:
                    for name, fn in (("stock", stock), ("tier", tier), ("kernel", kernel)):
                        for _ in range(10):
                            fn()
                        times = []
                        for _ in range(50):
                            st, en = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                            st.record()
                            fn()
                            en.record()
                            en.synchronize()
                            times.append(st.elapsed_time(en))
                        row[f"{name}_ms"] = round(statistics.median(times), 4)
                cases.append(row)
        res["cases"] = cases
        res["stats"] = dict(e.STATS)
        res["failed"] = bool(e._FAILED[0])
        res["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        res["verdict"] = "error"
        res["error"] = repr(exc)[:1000]
        res["traceback"] = traceback.format_exc()[-4000:]
    out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")
    print("MICRO", json.dumps({k: v for k, v in res.items() if k != "traceback"}, default = str), flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
