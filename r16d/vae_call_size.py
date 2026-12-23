#!/usr/bin/env python3
"""Decode-only test: size of one decoder attention call (execution only, the tile planner keeps its 1024 MiB).

Real VAE weights, prepared by Studio's own apply_speed_optims, one real picture encoded per shape, arms in the order
A B C D E E D C B A so that drift hits every arm alike. The 1024 MiB arm is today's code."""
import argparse, hashlib, json, statistics, sys, time, traceback, types
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--checkout", required=True)
ap.add_argument("--image", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--shapes", default="1024x1024,512x512,832x1216,1536x1536")
ap.add_argument("--arms", default="1024,256,128,64,32")
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--warm", type=int, default=1)
ap.add_argument("--tiny", action="store_true", help="CPU self-test: random small VAEs, no download")
a = ap.parse_args()
sys.path.insert(0, a.checkout + "/studio/backend")
import logging
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
log = logging.getLogger("r16d")
import numpy as np, torch
from PIL import Image
from core.inference import diffusion_vae_attn_chunked as C, diffusion_speed as SP, diffusion_vae_tiling as T
from core.inference.diffusion_families import detect_family

cuda = a.device == "cuda"
arms = [int(x) for x in a.arms.split(",")]
real_mode, size, modes = C.chunked_attention_mode, [arms[0]], []


def mode(budget=None):  # only the calls see this; score_budget_bytes(), which the planner reads, is untouched
    m = real_mode(size[0] * 2**20)
    modes.append(m)
    return m


C.chunked_attention_mode = mode
calls = []
real_half = C.half_math_sdpa


def half(q, k, v, scale=None):
    calls.append(int(q.shape[-2]))
    return real_half(q, k, v, scale)


C.half_math_sdpa = half
if a.tiny:  # CPU has a fused kernel for every head: take the ROCm route
    C.fused_sdpa_available, C._half_math_call = (lambda *x: False), (lambda q: q.dtype == torch.bfloat16)
    C.is_rocm_torch = lambda t: True
sync = torch.cuda.synchronize if cuda else (lambda: None)
res = {"torch": torch.__version__, "hip": torch.version.hip, "module": C.__file__, "cells": []}
if cuda:
    p = torch.cuda.get_device_properties(0)
    res.update(arch=getattr(p, "gcnArchName", ""), total_mib=p.total_memory // 2**20)
print("R16D_ENV", json.dumps(res), flush=True)
if cuda:
    from core.inference.diffusion_device import resolve_diffusion_device_target
    target = resolve_diffusion_device_target()
else:
    target = types.SimpleNamespace(backend="rocm", device=a.device, dtype=torch.bfloat16)
print("R16D_TARGET", target, flush=True)
MODELS = [("Z-Image-Turbo", "unsloth/Z-Image-Turbo", "AutoencoderKL"),
          ("FLUX.2-klein-4B", "unsloth/FLUX.2-klein-4B", "AutoencoderKLFlux2")]
for label, repo, cls in MODELS:
    try:
        import diffusers
        K = getattr(diffusers, cls)
        if a.tiny:
            torch.manual_seed(0)
            vae = K(block_out_channels=(32, 64), down_block_types=("DownEncoderBlock2D",) * 2,
                    up_block_types=("UpDecoderBlock2D",) * 2, layers_per_block=1, latent_channels=4,
                    **({"sample_size": 64} if cls == "AutoencoderKL" else {})).to(torch.bfloat16)
        else:
            vae = K.from_pretrained(repo, subfolder="vae", torch_dtype=torch.bfloat16)
        vae = vae.eval()
        pipe = types.SimpleNamespace(vae=vae, transformer=None)
        applied = SP.apply_speed_optims(pipe, target, is_gguf=False, family=detect_family(repo), speed_mode="default",
                                        logger=log)
        vae.to(a.device)
        print("R16D_SETUP", label, json.dumps({k: v for k, v in applied.items() if v}, default=str), flush=True)
    except Exception:
        print("R16D_ERROR", label, traceback.format_exc()[-1800:], flush=True)
        res["cells"].append({"model": label, "error": "setup"})
        continue
    for shape in a.shapes.split(","):
        w, h = map(int, shape.split("x"))
        cell = {"model": label, "shape": shape, "arms": {}}
        try:
            im = Image.open(a.image).convert("RGB")
            r = max(w / im.width, h / im.height)
            im = im.resize((round(im.width * r + .5), round(im.height * r + .5)), Image.LANCZOS).crop((0, 0, w, h))
            x = (torch.from_numpy(np.array(im)).permute(2, 0, 1)[None].to(a.device).to(torch.bfloat16) / 127.5 - 1)
            size[0] = arms[0]
            with torch.no_grad():
                z = vae.encode(x).latent_dist.mode()
            del x
            seq = arms + arms[::-1]
            out = {n: {"ms": [], "peak_mib": [], "calls": None} for n in arms}
            ref = refpx = None
            for rnd in range(-a.warm, a.rounds):
                for n in seq:
                    size[0] = n
                    calls.clear(); modes.clear()
                    if cuda:
                        torch.cuda.empty_cache() if rnd < 0 else None
                        sync(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                    t = time.perf_counter()
                    with torch.no_grad():
                        y = vae.decode(z).sample
                    sync()
                    ms = (time.perf_counter() - t) * 1000
                    o = out[n]
                    if rnd >= 0:
                        o["ms"].append(round(ms, 2))
                        if cuda:
                            o["peak_mib"].append(round((torch.cuda.max_memory_allocated() - base) / 2**20, 1))
                        continue
                    o["calls"], o["rows"] = len(calls), sorted(set(calls), reverse=True)[:3]
                    o["mode_half"], o["mode_chunked"] = sum(m.half for m in modes), sum(m.chunked for m in modes)
                    y = y.float().cpu()
                    px = ((y / 2 + .5).clamp(0, 1) * 255).round().byte()
                    if ref is None:
                        ref, refpx = y, px
                    o["raw_max_diff"] = max(o.get("raw_max_diff", 0.0), float((y - ref).abs().max()))
                    o["pixels_changed"] = max(o.get("pixels_changed", 0), int((px != refpx).sum()))
                    o["pixel_max_diff"] = max(o.get("pixel_max_diff", 0),
                                              int((px.int() - refpx.int()).abs().max()))
                    o["finite"] = bool(torch.isfinite(y).all())
                    del y
            b = out[arms[0]]
            first, last = b["ms"][0::2], b["ms"][1::2]
            cell["aa_noise_pct"] = round(100 * (statistics.median(last) / statistics.median(first) - 1), 2)
            for n in arms:
                o = out[n]
                o["median_ms"] = round(statistics.median(o["ms"]), 1)
                o["min_ms"], o["max_ms"] = min(o["ms"]), max(o["ms"])
                o["peak"] = max(o["peak_mib"], default=0)
                o["faster_pct"] = round(100 * (1 - o["median_ms"] / b["median_ms"]), 1)
                print("R16D", label, shape, f"{n} MiB: {o['median_ms']} ms ({o['min_ms']}-{o['max_ms']}), "
                      f"{o['faster_pct']}% faster, peak {o['peak']} MiB, calls {o['calls']} rows {o['rows']}, "
                      f"pixels changed {o['pixels_changed']} (max {o['pixel_max_diff']}), raw {o['raw_max_diff']:.3g}",
                      flush=True)
                cell["arms"][n] = o
            print("R16D_AA", label, shape, cell["aa_noise_pct"], "%", flush=True)
            tokens = (w // 8) * (h // 8) if not a.tiny else int(z.shape[-2]) * int(z.shape[-1])
            for n in arms:  # a call count that is not the planned one makes the cell VOID
                want = -(-tokens // max(1, min(tokens, n * 2**20 // (tokens * 4))))
                if out[n]["calls"] != want:
                    raise RuntimeError(f"VOID: {n} MiB made {out[n]['calls']} calls, planned {want}")
        except Exception:
            cell["error"] = traceback.format_exc()[-1800:]
            print("R16D_ERROR", label, shape, cell["error"], flush=True)
        res["cells"].append(cell)
        Path(a.out).write_text(json.dumps(res, indent=1))
    del vae, pipe
    if cuda:
        torch.cuda.empty_cache()
bad = [c for c in res["cells"] if "error" in c]
print("R16D_DONE", len(res["cells"]), "cells,", len(bad), "errors", flush=True)
sys.exit(1 if bad else 0)
