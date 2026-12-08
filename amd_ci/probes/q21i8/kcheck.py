#!/usr/bin/env python3
"""Per-call check of the eager fused q/k RMSNorm + RoPE kernel in one checkout, on the GPU: for the stock diffusers
RMSNorm forward and the eager tier's F.rms_norm forward, the kernel's output against the norm + RoPE pair it stands
in for (mismatching elements) and against an fp64 reference (mean / max abs error).

  python kcheck.py --root STUDIO_BACKEND --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--out", required = True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.root).resolve()))
    res: dict = {"root": a.root}
    try:
        import torch
        import torch.nn.functional as F
        from diffusers.models.transformers import transformer_qwenimage21 as mod

        from core.inference import diffusion_eager_patches as ep
        from core.inference import diffusion_qwenimage21_eager as e

        res["has_one_round"] = hasattr(e, "_one_round")
        assert e.install(), "eager step refused to install"
        g = torch.Generator(device = "cuda").manual_seed(0)
        B, S, H, D = 1, 4096, 24, 128
        x = (torch.randn(B, S, H, D, device = "cuda", generator = g) * 2.5).bfloat16()
        x[..., :4] *= 8  # a few outlier channels, as projected q/k carry
        w = (1 + 0.4 * torch.randn(D, device = "cuda", generator = g)).bfloat16()
        ang = torch.rand(S, D // 2, device = "cuda", generator = g) * 6.283
        freqs = torch.polar(torch.ones(S, D // 2, device = "cuda"), ang)
        norm = mod.RMSNorm(D, eps = 1e-6).to("cuda", torch.bfloat16)
        norm.weight.data.copy_(w)
        xd = x.double()
        ref = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim = True) + 1e-6) * w.double()
        ref = torch.view_as_real(torch.view_as_complex(ref.reshape(B, S, H, D // 2, 2))
                                 * freqs.to(torch.complex128)[None, :, None]).flatten(3)
        stock_fwd = mod.RMSNorm.forward
        ep_installed = ep._orig_rmsnorm_forward is not None

        def err(t):
            d = (t.double() - ref).abs()
            return {"mean": float(d.mean()), "max": float(d.max())}

        for name, fwd in (("stock_norm", None), ("eager_tier_norm", ep._rmsnorm_forward)):
            if fwd is not None:
                if ep._orig_rmsnorm_forward is None:
                    ep._orig_rmsnorm_forward = stock_fwd
                mod.RMSNorm.forward = fwd
            try:
                with torch.no_grad():
                    pair = mod.apply_rotary_emb_qwen(norm(x).to(x.dtype), freqs, use_real = False)
                    k0 = e.STATS["qk_fused"]
                    got = e._norm_rope(x, norm, freqs)
                    torch.cuda.synchronize()
                row = {"kernel_ran": got is not None and e.STATS["qk_fused"] > k0, "pair_err": err(pair)}
                if got is not None:
                    row["kernel_err"] = err(got)
                    row["kernel_vs_pair_mismatch"] = int((got != pair).sum())
                    row["elements"] = int(got.numel())
                res[name] = row
            finally:
                mod.RMSNorm.forward = stock_fwd
                if fwd is not None and not ep_installed:
                    ep._orig_rmsnorm_forward = None
        res["ok"] = True
    except Exception as exc:  # noqa: BLE001
        res["ok"] = False
        res["error"] = repr(exc)[:500]
        res["traceback"] = traceback.format_exc()[-3000:]
    Path(a.out).write_text(json.dumps(res, indent = 1), encoding = "utf-8")


if __name__ == "__main__":
    main()
