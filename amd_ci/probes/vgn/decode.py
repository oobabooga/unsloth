#!/usr/bin/env python3
"""One VAE decode arm per process at 1024^2, real public weights (no token). The latent is the stock encoder's mode of a
fixed synthetic image, made once by --arm prep. Arms:
  prep   make the latent
  fp32   stock decoder in float32 (accuracy reference)
  studio bf16 decoder with Studio's own VAE speed steps imported from --backend (ROCm: the attention chunk mode, the
         channels_last weight step, then diffusion_vae_fused.install), in the order its speed layer runs them.
  python decode.py --model klein|zimage --arm studio --backend <tree>/studio/backend --work DIR --out o.json --tag t
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import time
import traceback
from pathlib import Path

MODELS = {  # repo, class, image channels, 5-D (B, C, T, H, W) input
    "klein": ("unsloth/flux-3-image-klein", "AutoencoderKLFlux2", 3, False),
    "zimage": ("Tongyi-MAI/Z-Image-Turbo", "AutoencoderKL", 3, False),
    "q21": ("Qwen/Qwen-Image-2.1", "AutoencoderKLQwenImage21", 4, True),
}


def synthetic(res: int, ch: int = 3, five_d: bool = False):
    import torch
    y, x = torch.meshgrid(torch.linspace(-1, 1, res), torch.linspace(-1, 1, res), indexing = "ij")
    r = torch.sqrt(x * x + y * y)
    chans = [
        0.6 * torch.sin(6 * math.pi * x * y) + 0.3 * torch.tanh(8 * (r - 0.5)),
        0.7 * torch.cos(10 * r) * torch.exp(-r) + 0.2 * torch.sign(torch.sin(40 * x)),
        0.5 * y + 0.4 * ((x > 0.2) & (y < -0.1)).float() - 0.3 * torch.sin(90 * (x + y)) * (r < 0.3).float(),
    ]
    img = torch.stack(chans).clamp(-1, 1)
    if ch == 4:
        img = torch.cat([img, torch.ones(1, res, res)])
    img = img.unsqueeze(0)
    return img.unsqueeze(2) if five_d else img


def load_vae(model: str, dtype):
    import diffusers
    repo, cls, _, _ = MODELS[model]
    return getattr(diffusers, cls).from_pretrained(repo, subfolder = "vae", torch_dtype = dtype).cuda().eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required = True, choices = sorted(MODELS))
    ap.add_argument("--arm", required = True, choices = ("prep", "fp32", "studio"))
    ap.add_argument("--backend", required = True)
    ap.add_argument("--work", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--tag", default = "")
    ap.add_argument("--res", type = int, default = 1024)
    ap.add_argument("--reps", type = int, default = 5)
    a = ap.parse_args()
    res = {"model": a.model, "arm": a.arm, "tag": a.tag}
    out, work = Path(a.out), Path(a.work)
    work.mkdir(parents = True, exist_ok = True)
    try:
        if a.arm == "studio":
            sys.path.insert(0, a.backend)
        import diffusers
        import torch
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "diffusers": diffusers.__version__,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
        repo, cls, ch, five_d = MODELS[a.model]
        lat_p = work / f"latent_{a.model}_{a.res}.pt"
        t0 = time.time()
        dtype = torch.float32 if a.arm == "fp32" else torch.bfloat16
        vae = load_vae(a.model, dtype)
        res["load_s"] = round(time.time() - t0, 1)
        res["class"] = type(vae).__name__
        if a.arm == "prep":
            with torch.inference_mode():
                z = vae.encode(synthetic(a.res, ch, five_d).to("cuda", dtype)).latent_dist.mode().float().cpu()
            torch.save(z, lat_p)
            res["latent_shape"] = list(z.shape)
            out.write_text(json.dumps(res, default = str), encoding = "utf-8")
            return 0
        z = torch.load(lat_p).to("cuda", vae.dtype)
        VF = None
        if a.arm == "studio":
            import types
            from core.inference import diffusion_speed as S  # noqa: PLC0415
            from core.inference import diffusion_vae_attn_chunked as AC  # noqa: PLC0415
            from core.inference import diffusion_vae_fused as VF  # noqa: PLC0415
            pipe = types.SimpleNamespace(vae = vae)
            res["studio_steps"] = {
                "vae_attn_chunked": int(AC.install(vae, None, None)),
                "channels_last": bool(S._vae_channels_last(pipe, None, fused = S._fused_vae_planned(pipe))),
                "vae_fused": bool(S._install_fused_vae(pipe, None)),
            }
            res["studio_file"] = VF.__file__
            res["rocm_planned"] = bool(getattr(S, "_rocm_fused_vae_planned", lambda _p: None)(pipe))
        engaged = []

        def dec():
            before = dict(VF.ENGAGED) if VF else {}
            with torch.inference_mode():
                y = vae.decode(z, return_dict = False)[0]
            if VF:
                engaged.append({k: v - before.get(k, 0) for k, v in VF.ENGAGED.items() if v - before.get(k, 0)})
            return y

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        y = dec()
        torch.cuda.synchronize()
        res["first_ms"] = (time.perf_counter() - t) * 1e3
        ms = []
        for _ in range(a.reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            y = dec()
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t) * 1e3)
        res["ms"] = ms
        res["med_ms"] = st.median(ms)
        res["engaged_per_decode"] = engaged[-1] if engaged else {}
        res["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
        res["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        res["out_shape"] = list(y.shape)
        res["finite"] = bool(torch.isfinite(y).all())
        torch.save(y.float().cpu(), work / f"dec_{a.model}_{a.arm}_{a.tag}.pt")
    except Exception:  # noqa: BLE001
        res["error"] = traceback.format_exc()[-3000:]
    out.write_text(json.dumps(res, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
