#!/usr/bin/env python3
"""Which layer of a Wan 2.1 decode is wrong on gfx1151: every layer call against fp32 on the GPU, then on the CPU."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
os.environ["UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_PREBUILD"] = "0"
sys.path.insert(0, str(a.checkout / "studio" / "backend"))
import torch
import torch.nn.functional as F
import triton
import diffusers
from diffusers.models.autoencoders import autoencoder_kl_wan as W
from core.inference import diffusion_rocm_triton_conv3d as R
from core.inference import diffusion_vae_fused as VF

MIB = 2**20
WINO = "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_WINOGRAD"
is_base = a.state == "base"
obs = {
    "state": a.state, "router": R.__file__, "torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
    "arch": torch.cuda.get_device_properties(0).gcnArchName, "diffusers": diffusers.__version__,
    "platform": sys.platform, "decodes": [], "layers": [], "errors": [],
}


def save():
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")


def poison(value):
    torch.cuda.empty_cache()
    if value is None:
        return
    held = [torch.full((n * MIB // 2,), value, dtype = torch.float16, device = "cuda") for n in (512, 256, 128, 64, 64, 32, 16, 8, 4, 2)]
    del held


def rel(y, ref):
    y, ref = y.detach().float(), ref.detach().float()
    return float((y - ref).norm() / ref.norm().clamp_min(1e-20))


def clip(frames, h, w):
    t = torch.linspace(0, 1, frames).view(1, 1, -1, 1, 1)
    y = torch.linspace(0, 1, h).view(1, 1, 1, -1, 1)
    x = torch.linspace(0, 1, w).view(1, 1, 1, 1, -1)
    v = torch.cat([torch.sin(6.28 * (f * x + 0.5 * t)) * torch.cos(6.28 * (f * y - t)) for f in (3, 7, 19)], 1)
    return v.clone().clamp(-1, 1)


def psnr(p, q):
    e = ((p.clamp(-1, 1) - q.clamp(-1, 1)) ** 2).mean(dim = (0, 1, 3, 4))
    return [round(float(v), 1) for v in 10 * torch.log10(4 / e.clamp_min(1e-12))]


def plain(m, device):
    c = copy.copy(m)
    c.__dict__ = {k: v for k, v in m.__dict__.items() if k not in ("forward", "_conv_forward")}
    c._forward_hooks = type(m._forward_hooks)()
    c._forward_pre_hooks = type(m._forward_pre_hooks)()
    c._parameters = {k: None if p is None else torch.nn.Parameter(p.detach().float().to(device), requires_grad = False) for k, p in m._parameters.items()}
    c._modules = {k: plain(s, device) for k, s in m._modules.items() if s is not None}
    return c


KINDS = (torch.nn.Conv3d, torch.nn.Conv2d, W.WanRMS_norm, W.WanAttentionBlock)


def watch(vae, rows, arm):
    hooks = []

    def hook(name):
        def f(m, args, out):
            def ref_on(device):
                xs = [v.detach().float().to(device) if isinstance(v, torch.Tensor) else v for v in args]
                y = plain(m, device)(*xs)
                return [y, F.silu(y)] if isinstance(m, W.WanRMS_norm) else [y]

            finite_in = all(bool(torch.isfinite(v).all()) for v in args if isinstance(v, torch.Tensor))
            finite_out = bool(torch.isfinite(out).all())
            r = min((rel(out, y) for y in ref_on("cuda")), key = lambda v: v if v == v else 1e9)
            row = {"arm": arm, "layer": name, "kind": type(m).__name__, "x": list(args[0].shape), "contiguous": args[0].is_contiguous(),
                   "finite_in": finite_in, "finite_out": finite_out, "rel_gpu32": r}
            if not r < 1e-2:
                row["rel_cpu32"] = min((rel(out.cpu(), y) for y in ref_on("cpu")), key = lambda v: v if v == v else 1e9)
                d = (out.detach().float().cpu() - ref_on("cpu")[0])
                bad = ~(d.abs() < 0.05 * float(ref_on("cpu")[0].abs().max()))
                row["bad_share"] = float(bad.float().mean())
                idx = bad.nonzero()
                if len(idx):
                    row["bad_min"], row["bad_max"] = idx.min(0).values.tolist(), idx.max(0).values.tolist()
                row["again"] = rel(m.forward(*args), out) if finite_out else None
            rows.append(row)
        return f

    for n, m in [("post_quant_conv", vae.post_quant_conv), *vae.decoder.named_modules()]:
        if isinstance(m, KINDS):
            hooks.append(m.register_forward_hook(hook(n)))
    return hooks


def main():
    vae = diffusers.AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", subfolder = "vae", torch_dtype = torch.float32)
    vae = vae.eval().requires_grad_(False)
    v = clip(9, 480, 832)
    vae = vae.to("cuda")
    vae.enable_tiling()
    z = vae.encode(v.to("cuda")).latent_dist.mean
    obs["latent"] = [bool(torch.isfinite(z).all()), float(z.abs().max())]
    vae.disable_tiling()
    refs = []
    for value in (None, float("nan"), 0.0):
        poison(value)
        refs.append(vae.decode(z, return_dict = False)[0].float().cpu())
    obs["fp32_repeat_psnr"] = [psnr(refs[0], r) for r in refs[1:]]
    obs["fp32_vs_clip"] = [psnr(r, v) for r in refs]
    ref = refs[0]
    save()
    vae, z = vae.to(torch.bfloat16), z.to(torch.bfloat16)
    for arm in ("miopen", "routed") if is_base else ("miopen", "norm_only", "direct", "shipped"):
        R.uninstall(vae)
        VF.uninstall(vae)
        os.environ.pop(WINO, None)
        if arm == "direct":
            os.environ[WINO] = "0"
        if arm not in ("miopen", "norm_only"):
            R.install(vae)
        if arm != "miopen":
            VF.install(vae, None, encoder = False)
        for value in (float("nan"), 0.0, None):
            poison(value)
            y = vae.decode(z, return_dict = False)[0].float().cpu()
            obs["decodes"].append({"arm": arm, "freed memory": str(value), "psnr_vs_fp32": psnr(y, ref), "psnr_vs_clip": psnr(y, v)})
            print(obs["decodes"][-1], flush = True)
        rows = []
        hooks = watch(vae, rows, arm)
        poison(float("nan"))
        t0 = time.time()
        y = vae.decode(z, return_dict = False)[0].float().cpu()
        for h in hooks:
            h.remove()
        bad = [r for r in rows if not r["rel_gpu32"] < 1e-2 or not r["finite_out"]]
        obs["layers"].append({"arm": arm, "calls": len(rows), "psnr": psnr(y, ref), "bad": len(bad), "first_bad": bad[:12],
                              "worst": sorted(rows, key = lambda r: -r["rel_gpu32"] if r["rel_gpu32"] == r["rel_gpu32"] else -9e9)[:6]})
        print(json.dumps(obs["layers"][-1], indent = 1), f"{time.time() - t0:.0f} s", flush = True)
        save()
        gc.collect()


if a.state in ("base", "head"):
    try:
        with torch.no_grad():
            main()
    except Exception:
        obs["errors"].append(traceback.format_exc()[-2500:])
        print(obs["errors"][-1], flush = True)
save()
