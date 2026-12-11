#!/usr/bin/env python3
"""Wan fused block probe (PR 22832): on this checkout, does Studio's fused WanTransformerBlock engage on the GPU,
match the stock diffusers block bit for bit, and how long does one block take (stock vs installed forward)?

Observes only (criteria/wan_fused_rocm.py judges). One WanTransformerBlock at Wan2.2-TI2V-5B dims
(dim 3072, ffn 14336, 24 heads, cross-attn norm), random bf16 weights, per-token temb [1, L, 6, D], rotary from
diffusers' WanRotaryPosEmbed, no grad. Timing interleaves stock and installed forwards in one process.

  python wan_fused_probe.py --state base --checkout states/base --out obs.json [--tokens 8190] [--reps 7]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--reps", type = int, default = 7)
    args = ap.parse_args()
    co = Path(args.checkout).resolve()
    sys.path.insert(0, str(co / "studio" / "backend"))
    obs: dict = {"state": args.state, "checkout": str(co), "python": sys.executable}
    try:
        import torch

        obs.update(torch = torch.__version__, hip = getattr(torch.version, "hip", None),
                   gpu_available = torch.cuda.is_available())
        if torch.cuda.is_available():
            obs["arch"] = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""))
        try:
            import triton
            obs["triton"] = triton.__version__
        except Exception as exc:  # noqa: BLE001
            obs["triton_error"] = repr(exc)
        import diffusers
        from diffusers.models.transformers import transformer_wan as tw
        obs["diffusers"] = diffusers.__version__
        from core.inference import video_wan_fused as wf
        obs["module_file"] = wf.__file__

        dev, dt = "cuda", torch.bfloat16
        D, F, H = 3072, 14336, 24
        torch.manual_seed(0)
        blk = tw.WanTransformerBlock(D, F, H, qk_norm = "rms_norm_across_heads", cross_attn_norm = True, eps = 1e-6)
        with torch.no_grad():
            for p in blk.parameters():
                p.normal_(0, 0.02)
            blk.scale_shift_table.normal_(0, 1.0 / D**0.5)
            if getattr(blk.norm2, "weight", None) is not None:
                blk.norm2.weight.normal_(1.0, 0.1)
                blk.norm2.bias.normal_(0.0, 0.1)
        blk = blk.to(dev, dt)
        blk.scale_shift_table.data = blk.scale_shift_table.data.float()  # diffusers keeps it fp32
        if getattr(blk.norm2, "weight", None) is not None:
            blk.norm2.float()  # FP32LayerNorm params as loaded (_keep_in_fp32_modules)
        rope = tw.WanRotaryPosEmbed(128, (1, 2, 2), 1024)
        latents = torch.empty(1, 48, 21, 30, 52, device = dev)  # 832x480x81 -> 8190 tokens
        rotary = rope(latents)
        L = 21 * 15 * 26
        g = torch.Generator(device = "cpu").manual_seed(1)
        x = torch.randn(1, L, D, generator = g).to(dev, dt)
        enc = torch.randn(1, 512, D, generator = g).to(dev, dt)
        temb = (torch.randn(1, L, 6, D, generator = g) * 0.1).to(dev, dt)
        obs["tokens"] = L

        stock = tw.WanTransformerBlock.forward
        obs["wanted"] = bool(wf.wanted(dt, dev))
        obs["installed"] = bool(wf.install(dt, dev))
        fwd = tw.WanTransformerBlock.forward

        def run(f):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.no_grad():
                y = f(blk, x, enc, temb, rotary)
            torch.cuda.synchronize()
            return y, (time.perf_counter() - t) * 1000.0

        ref, _ = run(stock)
        got, first_ms = run(fwd)  # first installed call runs the self-check (head) or is stock (base)
        obs["first_call_ms"] = first_ms
        obs["bit_equal"] = bool(torch.equal(ref, got))
        obs["max_abs_diff"] = float((ref.float() - got.float()).abs().max())
        obs["finite"] = bool(torch.isfinite(got).all())
        run(stock)
        run(fwd)
        ts, tf = [], []
        for i in range(args.reps):
            for name, f in (("s", stock), ("f", fwd)) if i % 2 == 0 else (("f", fwd), ("s", stock)):
                _, ms = run(f)
                (ts if name == "s" else tf).append(ms)
        ts.sort()
        tf.sort()
        obs["stock_ms"], obs["installed_ms"] = ts, tf
        obs["stock_median_ms"], obs["installed_median_ms"] = ts[len(ts) // 2], tf[len(tf) // 2]
        obs["counts"] = wf.counts() if hasattr(wf, "counts") else None
        obs["verified"] = {str(k): v for k, v in getattr(wf, "_VERIFIED", {}).items()}
        # late kill switch on head: the exact diffusers forward again
        import os
        os.environ["UNSLOTH_DIFFUSION_WAN_FUSED_ROCM"] = "0"
        before = dict(wf.counts())
        late, _ = run(fwd)
        after = dict(wf.counts())
        del os.environ["UNSLOTH_DIFFUSION_WAN_FUSED_ROCM"]
        obs["kill_switch_bit_equal"] = bool(torch.equal(ref, late))
        obs["kill_switch_fused_delta"] = after["fused"] - before["fused"]
        wf.uninstall()
    except Exception as exc:  # noqa: BLE001
        obs["error"] = repr(exc)
        obs["traceback"] = traceback.format_exc()[-4000:]
    Path(args.out).write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
