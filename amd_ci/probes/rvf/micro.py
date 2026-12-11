#!/usr/bin/env python3
"""Per-op VAE norm(+SiLU) micro on this GPU: eager (the diffusers module code), Studio's Triton kernel (gate lifted
in-process, channels-last output as shipped on NVIDIA), and the layout-preserving candidate kernels at several block
configs. Accuracy of every arm vs an fp32 eager reference on the same card. One process, ABBA-interleaved rounds.

  python micro.py --kind rms|gn --backend <studio/backend tree> --out o.json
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

RMS_SHAPES = {  # Qwen-Image-2.1 decoder at 1024^2 (traced), then Qwen-Image (Wan 2.1 VAE) 1024^2, Wan 2.1 480p 21f
    "q21_144x1024": (1, 144, 1, 1024, 1024), "q21_288x1024": (1, 288, 1, 1024, 1024),
    "q21_288x512": (1, 288, 1, 512, 512), "q21_576x512": (1, 576, 1, 512, 512),
    "q21_576x256": (1, 576, 1, 256, 256), "q21_1152x256": (1, 1152, 1, 256, 256),
    "q21_1152x128": (1, 1152, 1, 128, 128), "q21_1152x64": (1, 1152, 1, 64, 64),
    "wan21_96x1024": (1, 96, 1, 1024, 1024), "wan21_192x512": (1, 192, 1, 512, 512),
    "wan21_384x256": (1, 384, 1, 256, 256), "wan21_384x128": (1, 384, 1, 128, 128),
    "wan21v_96x480x832x4": (1, 96, 4, 480, 832),
}
GN_SHAPES = {  # AutoencoderKL (FLUX.1 / Z-Image / SD) decoder at 1024^2, 32 groups
    "kl_512x128": (1, 512, 128, 128), "kl_512x256": (1, 512, 256, 256), "kl_512x512": (1, 512, 512, 512),
    "kl_256x512": (1, 256, 512, 512), "kl_256x1024": (1, 256, 1024, 1024), "kl_128x1024": (1, 128, 1024, 1024),
}
RMS_CFGS = {"s256c8": dict(block_s = 256, block_c = 8), "s512c4": dict(block_s = 512, block_c = 4),
            "s512c8": dict(block_s = 512, block_c = 8), "s1024c4": dict(block_s = 1024, block_c = 4, warps = 8),
            "s256c16": dict(block_s = 256, block_c = 16), "s128c16": dict(block_s = 128, block_c = 16)}
GN_CFGS = {"b2048t512": dict(block = 2048, target = 512), "b1024t512": dict(block = 1024, target = 512, warps = 4),
           "b4096t256": dict(block = 4096, target = 256), "b2048t1024": dict(block = 2048, target = 1024)}


def err(y, ref):
    d = (y.float() - ref)
    return {"max_abs": float(d.abs().max()), "rel_l2": float(d.norm() / ref.norm()),
            "mean_abs": float(d.abs().mean())}


def bench(fns: dict, rounds: int = 6, target_ms: float = 60.0) -> dict:
    import torch
    for f in fns.values():
        f()
    torch.cuda.synchronize()
    res = {k: [] for k in fns}
    names = list(fns)
    n_calls = {}
    for k in names:
        a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        a.record()
        fns[k]()
        b.record()
        b.synchronize()
        n_calls[k] = int(max(3, min(100, target_ms / max(a.elapsed_time(b), 1e-3))))
    for r in range(rounds):
        for k in (names if r % 2 == 0 else names[::-1]):
            a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            a.record()
            for _ in range(n_calls[k]):
                fns[k]()
            b.record()
            b.synchronize()
            res[k].append(a.elapsed_time(b) / n_calls[k])
    return {k: {"med_ms": st.median(v), "min_ms": min(v), "max_ms": max(v), "ms": v} for k, v in res.items()}


def studio_mod(backend: str):
    sys.path.insert(0, backend)
    from core.inference import diffusion_vae_fused as F  # noqa: PLC0415
    F.is_rocm_torch = lambda *_a, **_k: False  # lift only the ROCm refusal; Triton version / toolchain checks stay
    return F, bool(F.runtime_ok())


def run_rms(name, shape, F, studio_ok, dtype):
    import torch
    import torch.nn.functional as tF
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import QwenImage21RMS_norm
    import kern
    torch.manual_seed(0)
    c = shape[1]
    norm = QwenImage21RMS_norm(c, images = False).cuda()
    with torch.no_grad():
        norm.gamma.copy_(1 + 0.2 * torch.randn_like(norm.gamma))
    norm_d = QwenImage21RMS_norm(c, images = False).cuda().to(dtype)
    norm_d.load_state_dict(norm.state_dict())
    x = (torch.randn(shape, device = "cuda") * 3 + 0.5).to(dtype)
    with torch.no_grad():
        ref = tF.silu(norm(x.float()))
    fns = {"eager": lambda: tF.silu(norm_d(x))}
    if studio_ok:
        fns["studio_triton"] = lambda: F.rms_norm_act(x, norm_d, act = True)
    for k, cfg in RMS_CFGS.items():
        fns[f"new_{k}"] = (lambda cfg = cfg: kern.rms_norm_act(x, norm_d.gamma, norm_d.bias, norm_d.scale, True, **cfg))
    out = {"shape": shape, "dtype": str(dtype), "bytes_in": x.numel() * x.element_size(), "acc": {}}
    with torch.no_grad():
        for k, f in fns.items():
            try:
                y = f()
                out["acc"][k] = err(y, ref)
                out["acc"][k]["layout_cl"] = bool(not y.is_contiguous())
            except Exception:  # noqa: BLE001
                out["acc"][k] = {"error": traceback.format_exc()[-1500:]}
        ok = {k: f for k, f in fns.items() if "error" not in out["acc"][k]}
        out["time"] = bench(ok)
    del x, ref
    torch.cuda.empty_cache()
    return out


def run_gn(name, shape, F, studio_ok, dtype):
    import torch
    import torch.nn.functional as tF
    import kern
    torch.manual_seed(0)
    c = shape[1]
    norm = torch.nn.GroupNorm(32, c, eps = 1e-6).cuda()
    with torch.no_grad():
        norm.weight.copy_(1 + 0.2 * torch.randn_like(norm.weight))
        norm.bias.copy_(0.1 * torch.randn_like(norm.bias))
    norm_d = torch.nn.GroupNorm(32, c, eps = 1e-6).cuda().to(dtype)
    norm_d.load_state_dict(norm.state_dict())
    # a large common offset per channel stresses the variance (E[x^2] - E[x]^2 cancels badly in fp32)
    x = (torch.randn(shape, device = "cuda") * 2 + 8 * torch.randn(1, c, 1, 1, device = "cuda")).to(dtype)
    with torch.no_grad():
        ref = tF.silu(norm(x.float()))
    fns = {"eager": lambda: tF.silu(norm_d(x))}
    if studio_ok:
        fns["studio_triton"] = lambda: F.group_norm_act(x, norm_d, act = True)
    for k, cfg in GN_CFGS.items():
        fns[f"new_{k}"] = (lambda cfg = cfg: kern.group_norm_act(x, norm_d.weight, norm_d.bias, 32, norm_d.eps, True,
                                                                  **cfg))
    out = {"shape": shape, "dtype": str(dtype), "bytes_in": x.numel() * x.element_size(), "acc": {}}
    with torch.no_grad():
        for k, f in fns.items():
            try:
                y = f()
                out["acc"][k] = err(y, ref)
                out["acc"][k]["layout_cl"] = bool(not y.is_contiguous())
            except Exception:  # noqa: BLE001
                out["acc"][k] = {"error": traceback.format_exc()[-1500:]}
        ok = {k: f for k, f in fns.items() if "error" not in out["acc"][k]}
        out["time"] = bench(ok)
    del x, ref
    torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices = ("rms", "gn"), required = True)
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--dtype", default = "bf16")
    ap.add_argument("--only", default = "")
    a = ap.parse_args()
    import torch
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[a.dtype]
    res = {"kind": a.kind, "dtype": a.dtype, "shapes": {}}
    try:
        import triton
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
    except Exception as exc:  # noqa: BLE001
        res["env_error"] = repr(exc)
    try:
        F, studio_ok = studio_mod(a.backend)
    except Exception:  # noqa: BLE001
        F, studio_ok = None, False
        res["studio_error"] = traceback.format_exc()[-1500:]
    res["studio_runtime_ok"] = studio_ok
    shapes = RMS_SHAPES if a.kind == "rms" else GN_SHAPES
    fn = run_rms if a.kind == "rms" else run_gn
    for name, shape in shapes.items():
        if a.only and name not in a.only.split(","):
            continue
        t = time.time()
        try:
            res["shapes"][name] = fn(name, shape, F, studio_ok, dtype)
        except Exception:  # noqa: BLE001
            res["shapes"][name] = {"error": traceback.format_exc()[-2000:]}
        res["shapes"][name]["wall_s"] = round(time.time() - t, 1)
        Path(a.out).write_text(json.dumps(res, default = str), encoding = "utf-8")
    import kern
    res["count"] = dict(kern.COUNT)
    Path(a.out).write_text(json.dumps(res, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
