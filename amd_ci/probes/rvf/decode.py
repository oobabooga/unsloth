#!/usr/bin/env python3
"""One VAE decode arm per process: real weights (ungated repos, no token), an on-manifold latent (the stock encoder's
mode of a fixed synthetic image, made once by --arm prep and shared by every arm), decode at 1024^2.

  arms: prep | stock | fused | fp32   (fused = kern.install_decoder on the decoder; fp32 = stock in float32)
  python decode.py --model q21|qwen|zimage --arm stock --backend <studio/backend> --work DIR --out o.json [--tag r0]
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODELS = {
    "q21": ("Qwen/Qwen-Image-2.1", "AutoencoderKLQwenImage21", 4, True),
    "qwen": ("Qwen/Qwen-Image", "AutoencoderKLQwenImage", 3, True),
    "zimage": ("Tongyi-MAI/Z-Image-Turbo", "AutoencoderKL", 3, False),
}


def synthetic(ch: int, res: int):
    """Smooth gradients, rings, hard edges and fine stripes in [-1, 1]: a deterministic stand-in for a photo."""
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
    return img.unsqueeze(0)


def load(model: str, dtype):
    import diffusers
    import torch
    repo, cls, _, _ = MODELS[model]
    vae = getattr(diffusers, cls).from_pretrained(repo, subfolder = "vae", torch_dtype = dtype).cuda().eval()
    return vae


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required = True, choices = sorted(MODELS))
    ap.add_argument("--arm", required = True, choices = ("prep", "stock", "fused", "fp32", "studio"))
    ap.add_argument("--backend", required = True)
    ap.add_argument("--work", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--tag", default = "")
    ap.add_argument("--res", type = int, default = 1024)
    ap.add_argument("--reps", type = int, default = 5)
    a = ap.parse_args()
    res = {"model": a.model, "arm": a.arm, "tag": a.tag}
    out = Path(a.out)
    work = Path(a.work)
    work.mkdir(parents = True, exist_ok = True)
    try:
        import torch
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
        repo, cls, ch, five_d = MODELS[a.model]
        lat_p = work / f"latent_{a.model}_{a.res}.pt"
        t0 = time.time()
        vae = load(a.model, torch.float32 if a.arm == "fp32" else torch.bfloat16)
        res["load_s"] = round(time.time() - t0, 1)
        res["class"] = type(vae).__name__
        if a.arm == "prep":
            img = synthetic(ch, a.res).to("cuda", torch.bfloat16)
            if five_d:
                img = img.unsqueeze(2)
            with torch.inference_mode():
                z = vae.encode(img).latent_dist.mode().float().cpu()
            torch.save(z, lat_p)
            res["latent_shape"] = list(z.shape)
            out.write_text(json.dumps(res, default = str), encoding = "utf-8")
            return 0
        z = torch.load(lat_p).to("cuda", vae.dtype)
        if a.model == "qwen":  # Studio ships the one-frame 2-D conv path for this class: in every arm
            sys.path.insert(0, a.backend)
            from core.inference import diffusion_vae_single_frame as sf  # noqa: PLC0415
            res["single_frame"] = bool(sf.install(vae))
        if a.arm == "fused":
            import kern
            res["installed"] = kern.install_decoder(vae)
        if a.arm == "studio":  # Studio's own VAE speed steps from --backend, in the order its speed layer runs them
            import types
            sys.path.insert(0, a.backend)
            from core.inference import diffusion_speed as S  # noqa: PLC0415
            pipe = types.SimpleNamespace(vae = vae)
            res["studio_steps"] = {
                "vae_single_frame": bool(S._vae_single_frame(pipe, None)),
                "channels_last": bool(S._vae_channels_last(pipe, None, fused = S._fused_vae_planned(pipe))),
                "vae_fused": bool(S._install_fused_vae(pipe, None)),
            }
            from core.inference import diffusion_vae_fused as VF  # noqa: PLC0415
            res["studio_file"] = VF.__file__
        import kern
        counts = []

        def dec():
            before = dict(kern.COUNT)
            with torch.inference_mode():
                y = vae.decode(z, return_dict = False)[0]
            counts.append({k: kern.COUNT[k] - before[k] for k in before})
            return y
        torch.cuda.synchronize()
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
        res["counts_per_decode"] = counts[-1]
        if a.arm == "studio":
            res["engaged"] = dict(VF.ENGAGED)
        res["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        res["out_shape"] = list(y.shape)
        torch.save(y.float().clamp(-1, 1).cpu().to(torch.float32), work / f"dec_{a.model}_{a.arm}_{a.tag}.pt")
    except Exception:  # noqa: BLE001
        res["error"] = traceback.format_exc()[-3000:]
    out.write_text(json.dumps(res, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
