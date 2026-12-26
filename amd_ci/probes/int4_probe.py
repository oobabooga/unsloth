import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout", type=Path)
p.add_argument("--out", type=Path)
args = p.parse_args()
from unsloth.models import lora_rounding as r
import torch

assert Path(r.__file__).resolve().is_relative_to(args.checkout.resolve())
device = "cuda"
torch.manual_seed(3407)
obs = dict(hip=torch.version.hip, gpu=torch.cuda.get_device_name(), rows=[])
for size in (32, 64, 128):
    raw = torch.randn(192, 512) * .02
    raw[-4:] = 0
    def calibrate(x):
        peak = x.float().reshape(len(x), -1, size).abs().amax(-1)
        return (peak / 7.5).bfloat16().masked_fill(peak == 0, 1)
    def dequant(x, s):
        s = s.float().repeat_interleave(size, dim=1)
        return (x.float() / s).round().clamp(-8, 7) * s
    orig = calibrate(raw).to(device)
    base = dequant(raw.bfloat16().to(device), orig)
    A, B = torch.randn(8, 512), torch.randn(192, 8)
    B *= .003 * base.cpu().norm() / (B @ A).norm()
    A, B = A.to(device), B.to(device)
    for dtype in (torch.bfloat16, torch.float16):
        for lora in (False, True):
            delta = B @ A if lora else torch.zeros_like(base)
            x = (base + delta).to(dtype)
            new = calibrate(x)
            fn = (lambda i, j: B[i:j] @ A) if lora else None
            restored = None
            dense = None
            if hasattr(r, "keep_int4_scales"):
                restored = r.keep_int4_scales(x, fn, new)
                dense = r.keep_int4_scales(raw.to(device).to(dtype), None, new)
            s = new if restored is None else restored
            if lora:
                rounded = r.round_merged_on_grid(x, fn, s.float().repeat_interleave(size, 1), r.int_grid(4), "proj")
                if rounded is not None:
                    x = rounded
            out = dequant(x, s)
            obs["rows"].append(dict(size=size, dtype=str(dtype), lora=lora, gpu=out.is_cuda,
                used=restored is not None, dense_unchanged=dense is None,
                relative=float((out-base-delta).norm()/base.norm()),
                share=float(((out-base)*delta).sum()/delta.square().sum()) if lora else None,
                kept=float((s[:-4] == orig[:-4]).float().mean())))
obs["limits"] = []
for limit, change in ((-8,-1), (7,1), (7,.46875), (-8,-.375), (-8,-.4375)):
    base = torch.arange(8192, device=device).remainder(15).float().reshape(8, -1) - 7
    base[:, 0] = limit
    base[:, 1] = -8
    delta = torch.zeros_like(base)
    delta[:, 0] = change
    x = (base + delta).bfloat16()
    fresh = calibrate(x)
    s = r.keep_int4_scales(x, lambda i, j: delta[i:j], fresh) if hasattr(r, "keep_int4_scales") else fresh
    rounded = r.round_merged_on_grid(x, lambda i,j: delta[i:j], s.float().repeat_interleave(size,1), r.int_grid(4), "proj")
    saved = dequant(x if rounded is None else rounded, s)
    obs["limits"].append(dict(limit=limit, change=change, observed=float(saved[0,0]),
        error=float((saved[:,0]-x[:,0]).abs().max()),
        matched=bool((s[:,0] == fresh[:,0]).all()), neighbors=bool((s[:,1:] == 1).all())))
args.out.write_text(json.dumps(obs), encoding="utf-8")
