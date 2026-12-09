#!/usr/bin/env python3
"""Probe: does Studio's MXFP8 / NVFP4 Blackwell gate run its device probe on a ROCm card (gfx1151 reads 11.5)?
Observes only (judged by criteria/rocm_bw_caps.py). JSON to --out only.

Per state, with this checkout's studio/backend first on sys.path:
  mxfp8      5 calls of mxfp8_runtime_reason(cuda:0): reason, seconds, and how many probe tensors (torch.randn),
             mx_quantize_activation calls and torch._scaled_mm calls each call made (pass-through counters)
  backends   3 calls of comfy_block_backends(scan with 240 mxfp8 layers) as a load does: chosen runtime + seconds
  dense      the dequantized path an mxfp8 layer takes when no runtime keeps it: a fixed bf16 Linear forward on the
             GPU, output sha256 (the render path both states use when the backend is None)
  nvfp4      _resolve_backend(0) with UNSLOTH_NVFP4_DIFFUSION=1: backend, reason, flashinfer import attempts
  protect    default_model_spec(0)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path


def _err(e: BaseException, n: int = 300) -> str:
    return f"{type(e).__name__}: {str(e)[:n]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    obs: dict = {"state": a.state}
    try:
        backend_dir = str(Path(a.checkout).resolve() / "studio" / "backend")
        sys.path.insert(0, backend_dir)
        os.environ["UNSLOTH_NVFP4_DIFFUSION"] = "1"
        import torch

        props = torch.cuda.get_device_properties(0)
        obs.update(
            torch = torch.__version__,
            hip = getattr(torch.version, "hip", None),
            arch = str(getattr(props, "gcnArchName", "")),
            capability = list(torch.cuda.get_device_capability(0)),
            has_e8m0 = hasattr(torch, "float8_e8m0fnu"),
            platform = sys.platform,
        )
        import core.inference.diffusion_comfy_block as cb
        import core.inference.diffusion_nvfp4_ops as ops
        import core.inference.diffusion_nvfp4_protect as protect
        from core.inference.rocm_bf16 import is_rocm_torch

        obs["module_file"] = cb.__file__
        obs["module_in_checkout"] = str(Path(cb.__file__).resolve()).startswith(backend_dir)
        obs["is_rocm_torch"] = bool(is_rocm_torch(torch))

        counts = {"randn": 0, "mx_quant": 0, "scaled_mm": 0}
        real_randn, real_mm, real_mxq = torch.randn, torch._scaled_mm, cb.mx_quantize_activation

        def randn(*x, **k):
            counts["randn"] += 1
            return real_randn(*x, **k)

        def scaled_mm(*x, **k):
            counts["scaled_mm"] += 1
            return real_mm(*x, **k)

        def mxq(*x, **k):
            counts["mx_quant"] += 1
            return real_mxq(*x, **k)

        torch.randn, torch._scaled_mm, cb.mx_quantize_activation = randn, scaled_mm, mxq
        target = types.SimpleNamespace(torch_device = "cuda:0", dtype = torch.bfloat16)
        calls = []
        for _ in range(5):
            before = dict(counts)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            reason = cb.mxfp8_runtime_reason(target)
            torch.cuda.synchronize()
            calls.append({
                "reason": reason,
                "seconds": round(time.perf_counter() - t0, 6),
                **{k: counts[k] - before[k] for k in counts},
            })
        obs["mxfp8"] = {"calls": calls, "cached": {str(k): v for k, v in cb._MX_PROBE.items()}}

        scan = types.SimpleNamespace(counts = lambda: {"mxfp8": 240})
        loads = []
        for _ in range(3):
            before = dict(counts)
            t0 = time.perf_counter()
            out = cb.comfy_block_backends(scan, target, "krea-2", dtype = torch.bfloat16)
            torch.cuda.synchronize()
            loads.append({"out": out, "seconds": round(time.perf_counter() - t0, 6),
                          **{k: counts[k] - before[k] for k in counts}})
        obs["backends"] = loads
        torch.randn, torch._scaled_mm, cb.mx_quantize_activation = real_randn, real_mm, real_mxq

        gen = torch.Generator().manual_seed(1234)
        w = torch.randn(256, 512, generator = gen).to(torch.bfloat16).cuda()
        x = torch.randn(64, 512, generator = gen).to(torch.bfloat16).cuda()
        y = torch.nn.functional.linear(x, w).float().cpu().numpy().tobytes()
        obs["dense_sha256"] = hashlib.sha256(y).hexdigest()

        seen = {"flashinfer_import": 0}
        real_avail = ops._flashinfer_available

        def avail():
            seen["flashinfer_import"] += 1
            return real_avail()

        ops._flashinfer_available = avail
        backend, why = ops._resolve_backend(0)
        obs["nvfp4"] = {"backend": backend, "reason": why, **seen,
                        "comfy": list(cb.comfy_block_backend("nvfp4", target, "krea-2"))}
        obs["protect_default"] = protect.default_model_spec(0)
    except Exception as e:  # noqa: BLE001
        obs["error"] = _err(e)
        obs["traceback"] = traceback.format_exc()[-3000:]
    a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
