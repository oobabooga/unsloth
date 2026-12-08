#!/usr/bin/env python3
"""Probe: Muon Newton-Schulz on a ROCm GPU, per state. Observes only; JSON to --out.

Loads this checkout's unsloth/optimizers/muon.py by path (as the repo's tests do). For a few shapes (2-D wide,
tall, square, 3-D stacks) it runs zeropower_via_newtonschulz in bfloat16 on the GPU and measures the relative
error against the same Newton-Schulz polynomial in fp64 on the CPU. It records whether the Gram-space / half-Gram
Triton path engaged (call counters, dispatch predicates), then calls the Triton kernels directly (diagnostic: they
are gated off under HIP) and runs three UnslothMuon steps on a small GPU model (parameter fingerprint).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
obs: dict = {"state": a.state, "checks": {}, "metrics": {}, "info": {}}


def save():
    a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")


def check(name, ok, detail = "", head_required = False):
    obs["checks"][name] = {"ok": ok, "detail": str(detail)[:1500], "head_required": head_required}


try:
    import torch
    obs["gpu"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                  "available": torch.cuda.is_available(),
                  "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    opt_dir = Path(a.checkout) / "unsloth" / "optimizers"
    spec = importlib.util.spec_from_file_location("_ac1_muon", opt_dir / "muon.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules["_ac1_muon"] = M
    spec.loader.exec_module(M)
    obs["info"]["has_gram_gpu"] = hasattr(M, "_use_gram_gpu")
    CO = tuple(getattr(M, "DEFAULT_NS_COEFFICIENTS", (3.4445, -4.7750, 2.0315)))
    import os as _os
    dev = _os.environ.get("AC1_DEV", "cuda")
    if dev == "cpu":
        torch.cuda.synchronize = lambda *a, **k: None

    def ref_ns(G, steps = 5, eps = 1e-7):
        X = G.double().cpu()
        tall = X.size(-2) > X.size(-1)
        if tall:
            X = X.mT
        X = X / (X.norm(dim = (-2, -1), keepdim = True) + eps)
        a_, b_, c_ = CO
        for _ in range(steps):
            A = X @ X.mT
            B = b_ * A + c_ * A @ A
            X = a_ * X + B @ X
        return X.mT if tall else X

    shapes = {"2d_wide_512x1536": (512, 1536), "2d_tall_1536x512": (1536, 512),
              "2d_square_1024": (1024, 1024), "2d_wide_2048x6144": (2048, 6144),
              "stack_wide_4x384x1024": (4, 384, 1024), "stack_moe_8x512x1536": (8, 512, 1536)}
    counters = lambda: {k: dict(getattr(M, k)) for k in ("_GRAM_GPU_CALLS", "_HALF_GRAM_CALLS") if hasattr(M, k)}
    obs["info"]["counters_before"] = counters()
    for name, shp in shapes.items():
        torch.manual_seed(0)
        G = torch.randn(*shp, dtype = torch.float32)
        try:
            Gd = G.to(dev, torch.bfloat16)
            if hasattr(M, "_use_gram_gpu"):
                Y = Gd if shp[-2] <= shp[-1] else Gd.mT
                obs["info"][f"use_gram_gpu[{name}]"] = bool(M._use_gram_gpu(Y, torch.bfloat16, 5, CO))
            if hasattr(M, "_use_half_gram"):
                Y = Gd if shp[-2] <= shp[-1] else Gd.mT
                obs["info"][f"use_half_gram[{name}]"] = bool(M._use_half_gram(Y, torch.bfloat16))
            out = M.zeropower_via_newtonschulz(Gd, CO, 5, 1e-7, dtype = torch.bfloat16)
            torch.cuda.synchronize()
            ref = ref_ns(G)
            o = out.double().cpu()
            finite = bool(torch.isfinite(o).all())
            err = float((o - ref).norm() / ref.norm())
            obs["metrics"][f"relerr_vs_fp64[{name}]"] = err
            check(f"{name}: finite, on GPU, shape kept, rel err vs fp64 < 0.05",
                  finite and out.is_cuda and tuple(out.shape) == shp and err < 0.05,
                  f"rel err {err:.4g}, dtype {out.dtype}, device {out.device}")
        except Exception as e:  # noqa: BLE001
            check(f"{name}: finite, on GPU, shape kept, rel err vs fp64 < 0.05", False,
                  f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")
    obs["info"]["counters_after"] = counters()
    obs["info"]["half_gram_broken"] = list(getattr(M, "_HALF_GRAM_BROKEN", []))
    calls = obs["info"]["counters_after"].get("_GRAM_GPU_CALLS", {}).get("triton", 0)
    hcalls = obs["info"]["counters_after"].get("_HALF_GRAM_CALLS", {}).get("triton", 0)
    obs["info"]["engaged_triton_calls"] = {"gram_gpu": calls, "half_gram": hcalls}

    # Diagnostic: the Triton kernels called directly on the ROCm GPU (the dispatcher gates them off under HIP).
    try:
        K = M._half_gram_kernel() if hasattr(M, "_half_gram_kernel") else None
        obs["info"]["triton_kernel_module"] = K is not None
        if K is not None and hasattr(K, "gram_newton_schulz_sym"):
            torch.manual_seed(0)
            G = torch.randn(2, 512, 1536)
            Y = G.to(dev, torch.bfloat16)
            Y = Y / Y.float().norm(dim = (-2, -1), keepdim = True).clamp(min = 1e-7).to(Y.dtype)
            out = K.gram_newton_schulz_sym([Y], CO, M._gram_gpu_blocks(5))
            torch.cuda.synchronize()
            ref = ref_ns(G)
            err = float((out.double().cpu() - ref).norm() / ref.norm())
            obs["info"]["direct_gram_kernel_relerr"] = err
        if K is not None and hasattr(K, "newton_schulz_sym"):
            torch.manual_seed(0)
            G = torch.randn(2, 512, 1536)
            Y = G.to(dev, torch.bfloat16)
            Y = Y / Y.float().norm(dim = (-2, -1), keepdim = True).clamp(min = 1e-7).to(Y.dtype)
            out = K.newton_schulz_sym([Y], CO, 5)
            torch.cuda.synchronize()
            ref = ref_ns(G)
            obs["info"]["direct_half_gram_kernel_relerr"] = float((out.double().cpu() - ref).norm() / ref.norm())
    except Exception as e:  # noqa: BLE001
        obs["info"]["direct_kernel_error"] = f"{type(e).__name__}: {e}"[:1500]

    # Optimizer steps on the GPU: fingerprint (base and head should agree when the path is gated off) + wall time.
    try:
        torch.manual_seed(0)
        w1 = torch.nn.Parameter(torch.randn(1024, 2560, device = dev, dtype = torch.bfloat16) * 0.02)
        w2 = torch.nn.Parameter(torch.randn(4, 512, 1536, device = dev, dtype = torch.bfloat16) * 0.02)
        opt = M.UnslothMuon([{"params": [w1, w2], "use_muon": True}], lr = 0.02, ns_dtype = torch.bfloat16)
        times = []
        for i in range(6):
            g = torch.Generator(device = "cpu").manual_seed(100 + i)
            w1.grad = torch.randn(w1.shape, generator = g).to(dev, torch.bfloat16)
            w2.grad = torch.randn(w2.shape, generator = g).to(dev, torch.bfloat16)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.step()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        fp = [float(w1.double().abs().sum()), float(w2.double().abs().sum())]
        finite = bool(torch.isfinite(w1).all() and torch.isfinite(w2).all())
        obs["info"]["optimizer_fingerprint"] = fp
        obs["info"]["optimizer_step_ms_shared_gpu_not_evidence"] = [round(t * 1e3, 2) for t in times]
        obs["compare_equal"] = {"optimizer_fingerprint_w1": fp[0], "optimizer_fingerprint_w2": fp[1]}
        check("UnslothMuon 6 steps on GPU finite", finite, f"fingerprint {fp}")
    except Exception as e:  # noqa: BLE001
        check("UnslothMuon 6 steps on GPU finite", False, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")
except Exception as e:  # noqa: BLE001
    obs["fatal"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
save()
