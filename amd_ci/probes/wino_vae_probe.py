#!/usr/bin/env python3
"""Real Wan 2.2 / Wan 2.1 / LTX-2 VAE decodes on gfx1151 through Studio's conv3d router, against a fp32 decode."""
from __future__ import annotations

import argparse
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
from core.inference import diffusion_rocm_triton_conv3d as R
from core.inference import diffusion_vae_fused as VF
from core._rocm_wide_head_sdpa import install_rocm_wide_head_sdpa_guard

wide_head_guard = install_rocm_wide_head_sdpa_guard()

obs = {
    "state": a.state, "router": R.__file__, "torch": torch.__version__, "hip": torch.version.hip,
    "wide_head_guard": wide_head_guard, "arch": torch.cuda.get_device_properties(0).gcnArchName, "triton": triton.__version__,
    "diffusers": diffusers.__version__, "kernels": [], "decodes": [], "errors": [],
}
assert a.checkout.resolve() in Path(R.__file__).resolve().parents
WINO = "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_WINOGRAD"
MIB = 2**20
is_base = a.state == "base"
mod = R._kernels()
hits = {"wino": 0}
_w = mod.conv3d_winograd_hw_f4x3


def _counted(*x, **k):
    hits["wino"] += 1
    return _w(*x, **k)


mod.conv3d_winograd_hw_f4x3 = _counted


def save():
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")


def poison():
    """Freed blocks full of NaN: a read past a buffer's own rows shows in the result."""
    torch.cuda.empty_cache()
    sizes = (256, 128, 64, 64, 32, 16, 8, 4, 2)
    held = [torch.full((n * MIB // 2,), float("nan"), dtype = torch.float16, device = "cuda") for n in sizes]
    del held


CASES = (
    (1, 160, 4, 66, 66, 96, 3, "bfloat16"), (2, 192, 4, 65, 71, 128, 3, "bfloat16"),
    (1, 200, 4, 130, 131, 100, 3, "bfloat16"), (1, 384, 6, 178, 322, 384, 3, "bfloat16"),
    (1, 1024, 4, 90, 162, 1024, 3, "bfloat16"), (1, 512, 20, 46, 82, 512, 3, "float16"),
    (4, 384, 1, 120, 208, 192, 1, "bfloat16"), (3, 192, 1, 97, 101, 96, 1, "float16"),
    (1, 170, 5, 270, 34, 97, 3, "bfloat16"),
)


def kernels():
    g = torch.Generator().manual_seed(0)
    mod.ALLOW_WINOGRAD = True
    for N, C, D, H, W, K, T, dt in CASES:
        dtype = getattr(torch, dt)
        x = torch.randn((N, C, D, H, W), generator = g).to("cuda", dtype)
        w = (torch.randn((K, C, T, 3, 3), generator = g) * 0.05).to("cuda", dtype)
        b = torch.randn((K,), generator = g).to("cuda", dtype)
        pad = (0, 1, 1) if T == 1 else (0, 0, 0)
        poison()
        before = hits["wino"]
        if T == 3 or is_base:
            y = mod.conv3d(x, w, b, 1, pad, 1)
        else:
            y = mod.conv2d_planes(x, w.squeeze(2), b, pad)
        ran = hits["wino"] - before
        ref = torch.cat([F.conv3d(x[n : n + 1].float(), w.float(), b.float(), 1, pad) for n in range(N)])
        d = y.float() - ref
        obs["kernels"].append({
            "x": [N, C, D, H, W], "k": [K, T], "dtype": dt, "winograd": ran, "finite": bool(torch.isfinite(y).all()),
            "rel": float(d.norm() / ref.norm()), "worst": float(d.abs().max() / ref.abs().max()),
        })
        print(obs["kernels"][-1], flush = True)
        del x, w, b, y, ref, d
        gc.collect()
        torch.cuda.empty_cache()
        save()


def clip(frames, h, w):
    t = torch.linspace(0, 1, frames).view(1, 1, -1, 1, 1)
    y = torch.linspace(0, 1, h).view(1, 1, 1, -1, 1)
    x = torch.linspace(0, 1, w).view(1, 1, 1, 1, -1)
    v = torch.cat([torch.sin(6.28 * (f * x + 0.5 * t)) * torch.cos(6.28 * (f * y - t)) for f in (3, 7, 19)], 1)
    g = torch.Generator().manual_seed(1)
    noise = torch.randn((frames, 3, h // 4, w // 4), generator = g)
    v = v + 0.15 * F.interpolate(noise, size = (h, w), mode = "bilinear").permute(1, 0, 2, 3)[None]
    v[..., h // 4 : h // 2, w // 4 : w // 2] = 0.8
    return v.clamp(-1, 1)


def psnr(p, q):
    e = ((p.clamp(-1, 1) - q.clamp(-1, 1)) ** 2).mean(dim = (0, 1, 3, 4))
    d = 10 * torch.log10(4 / e.clamp_min(1e-12))
    return round(float(d.mean()), 2), round(float(d.min()), 2)


def decode(vae, z):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad(), R.hold_builds(False):
        y = vae.decode(z, return_dict = False)[0]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated()
    out = y.float().cpu()
    del y
    return out, dt, peak, torch.cuda.memory_allocated()


def model(name, cls, repo, frames, h, w, reference = True):
    klass = {"wan": diffusers.AutoencoderKLWan, "ltx": diffusers.AutoencoderKLLTX2Video}[cls]
    vae = klass.from_pretrained(repo, subfolder = "vae", torch_dtype = torch.float32)
    vae = vae.eval().requires_grad_(False)
    t0 = time.time()
    if reference:  # on the CPU: MIOpen builds a kernel per 32-bit shape for half an hour
        z = vae.encode(clip(frames, h, w)).latent_dist.mean
        ref = vae.decode(z, return_dict = False)[0].float()
    else:
        z = torch.randn((1, 128, (frames - 1) // 8 + 1, h // 32, w // 32), generator = torch.Generator().manual_seed(2))
        ref = None
    print(f"reference on the CPU: {time.time() - t0:.0f} s", flush = True)
    vae, z = vae.to("cuda", torch.bfloat16), z.to("cuda", torch.bfloat16)
    gc.collect()
    torch.cuda.empty_cache()
    weights = torch.cuda.memory_allocated()
    first = None
    for arm in ("shipped",) if is_base else ("direct", "shipped", "shipped_keep"):
        if arm == "shipped_keep" and cls != "ltx":
            continue
        os.environ.pop(WINO, None)
        if arm.startswith("direct"):
            os.environ[WINO] = "0"
        R.uninstall(vae)
        VF.uninstall(vae)
        R.reset_counts()
        hits["wino"] = 0
        rec = {
            "model": name, "arm": arm, "routed": R.install(vae), "fused_norms": VF.install(vae, None, encoder = False),
            "size": [frames, h, w], "weights_mib": weights // MIB, "s": [], "peak_mib": [], "held_after_mib": [],
        }
        if arm == "shipped_keep":
            mod.KEEP_WINOGRAD_FILTERS = True
        for _ in range(3):
            poison()
            out, dt, peak, held = decode(vae, z)
            rec["s"].append(round(dt, 3))
            rec["peak_mib"].append((peak - weights) // MIB)
            rec["held_after_mib"].append((held - weights) // MIB)
        rec["counts"], rec["winograd_calls"] = dict(R.COUNTS), hits["wino"]
        rec["finite"] = bool(torch.isfinite(out).all())
        if ref is not None:
            rec["psnr_vs_fp32"] = psnr(out, ref)
        elif first is None:
            first = out
        else:
            rec["psnr_vs_first_arm"] = psnr(out, first)
        obs["decodes"].append(rec)
        print(rec, flush = True)
        save()
    R.uninstall(vae)
    VF.uninstall(vae)


todo = [("kernels", kernels)] if a.state == "head" else []
if a.state in ("base", "head"):
    wan21, wan22, ltx2 = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "dg845/LTX-2.3-Diffusers"
    todo += [
        ("wan2.2 480p", lambda: model("wan2.2 480p", "wan", wan22, 17, 480, 832)),
        ("ltx2.3 512p", lambda: model("ltx2.3 512p", "ltx", ltx2, 33, 512, 768)),
        ("ltx2.3 704p", lambda: model("ltx2.3 704p", "ltx", ltx2, 49, 704, 1280, False)),
    ]
for name, fn in todo:
    t0 = time.time()
    try:
        with torch.no_grad():
            fn()
    except Exception:
        obs["errors"].append([name, traceback.format_exc()[-1500:]])
        print(obs["errors"][-1][1], flush = True)
    print(f"== {name}: {time.time() - t0:.0f} s", flush = True)
    gc.collect()
    torch.cuda.empty_cache()
    save()
save()
