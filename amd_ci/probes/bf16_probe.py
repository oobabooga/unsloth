#!/usr/bin/env python3
"""bf16 probe: does this checkout compute in bf16 on the AMD GPU, and does unsloth agree?

Observes only (criteria/bf16_no_regression.py judges). Per state it records:
  setup    torch version, torch.version.hip, the device the tensors landed on and its gcnArchName,
           torch.cuda.is_bf16_supported(), the interpreter that ran it
  matmul   a bf16 matmul on the GPU: output dtype, finite, relative error against the fp32 product
  lora     one tiny LoRA training step (frozen base Linear plus trainable A/B), run in bf16 and in
           fp32 from the same seed: losses before and after the step, finite, the bf16/fp32 gaps
  unsloth  where `import unsloth` resolved from (must be this checkout when it ships unsloth/),
           unsloth.is_bfloat16_supported(), or the import error

The checkout goes first on sys.path, so a base arm imports the base tree even when Studio's installer
put the head tree into the venv as an editable install. A device check reads torch.version.hip before
anything else: gfx1151 reports capability (11, 5), which a CUDA-minded check takes for sm_115.

  python bf16_probe.py --state base --checkout states/base --out obs.json [--unsloth auto|required|skip]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path


def _rel(a, b) -> float:
    import torch
    den = float(torch.linalg.vector_norm(b.float()))
    return float(torch.linalg.vector_norm(a.float() - b.float())) / (den if den else 1.0)


def matmul_check(dev: str, n: int = 256) -> dict:
    import torch
    g = torch.Generator(device = "cpu").manual_seed(0)
    a = torch.randn(n, n, generator = g).to(dev)
    b = torch.randn(n, n, generator = g).to(dev)
    ref = a @ b
    out = a.to(torch.bfloat16) @ b.to(torch.bfloat16)
    if dev != "cpu":
        torch.cuda.synchronize()
    return {"dtype": str(out.dtype), "device": str(out.device), "finite": bool(torch.isfinite(out).all()),
            "rel_err_vs_fp32": _rel(out, ref), "n": n}


def lora_step(dev: str, dtype_name: str, d: int = 64, r: int = 8, batch: int = 32, lr: float = 0.5) -> dict:
    """One SGD step on a LoRA adapter over a frozen Linear, in `dtype_name`, from a fixed seed."""
    import torch
    dtype = getattr(torch, dtype_name)
    g = torch.Generator(device = "cpu").manual_seed(1)
    w = (torch.randn(d, d, generator = g) / math.sqrt(d))
    a = (torch.randn(r, d, generator = g) / math.sqrt(d))
    bm = (torch.randn(d, r, generator = g) * 0.01)
    x = torch.randn(batch, d, generator = g)
    y = torch.randn(batch, d, generator = g)
    w, x, y = (t.to(dev, dtype) for t in (w, x, y))
    a = a.to(dev, dtype).requires_grad_(True)
    bm = bm.to(dev, dtype).requires_grad_(True)

    def loss_fn():
        h = x @ w.T + (x @ a.T) @ bm.T
        return torch.nn.functional.mse_loss(h.float(), y.float())

    loss0 = loss_fn()
    loss0.backward()
    grads = {"a": a.grad.detach().float().cpu(), "b": bm.grad.detach().float().cpu()}
    with torch.no_grad():
        a -= lr * a.grad
        bm -= lr * bm.grad
    loss1 = loss_fn()
    if dev != "cpu":
        torch.cuda.synchronize()
    return {"dtype": dtype_name, "param_dtype": str(a.dtype), "device": str(a.device),
            "loss0": float(loss0.detach()), "loss1": float(loss1.detach()),
            "finite": bool(math.isfinite(float(loss0.detach())) and math.isfinite(float(loss1.detach()))),
            "_grads": grads}


def observe(checkout: str, unsloth_mode: str) -> dict:
    obs: dict = {"python": sys.executable, "checkout": checkout, "pid": os.getpid()}
    t0 = time.time()
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = f"{type(e).__name__}: {e}"
        return obs
    obs["torch"] = torch.__version__
    obs["torch_file"] = torch.__file__
    obs["hip"] = getattr(torch.version, "hip", None)
    obs["cuda_version"] = getattr(torch.version, "cuda", None)
    obs["gpu_available"] = bool(torch.cuda.is_available())
    dev = "cuda" if obs["gpu_available"] else "cpu"
    obs["device"] = dev
    if obs["gpu_available"]:
        props = torch.cuda.get_device_properties(0)
        obs["device_name"] = props.name
        obs["arch"] = getattr(props, "gcnArchName", "") or ""
        obs["capability"] = list(torch.cuda.get_device_capability(0))
        try:
            obs["torch_bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        except Exception as e:  # noqa: BLE001
            obs["torch_bf16_supported_error"] = f"{type(e).__name__}: {e}"
    try:
        obs["matmul"] = matmul_check(dev)
    except Exception as e:  # noqa: BLE001
        obs["matmul_error"] = f"{type(e).__name__}: {e}"
    try:
        lb = lora_step(dev, "bfloat16")
        lf = lora_step(dev, "float32")
        obs["lora_bf16"] = {k: v for k, v in lb.items() if not k.startswith("_")}
        obs["lora_fp32"] = {k: v for k, v in lf.items() if not k.startswith("_")}
        obs["lora_loss_rel_gap"] = abs(lb["loss0"] - lf["loss0"]) / max(abs(lf["loss0"]), 1e-12)
        gaps = [_rel(lb["_grads"][k], lf["_grads"][k]) for k in ("a", "b")]
        obs["lora_grad_rel_gaps"] = gaps
        # max() keeps the first value when a later one is NaN: check each before reducing.
        obs["lora_grad_rel_gap"] = max(gaps) if all(math.isfinite(g) for g in gaps) else None
    except Exception as e:  # noqa: BLE001
        obs["lora_error"] = f"{type(e).__name__}: {e}"
    obs["torch_seconds"] = round(time.time() - t0, 2)

    ships_unsloth = (Path(checkout) / "unsloth" / "__init__.py").is_file()
    obs["checkout_ships_unsloth"] = ships_unsloth
    if unsloth_mode == "required" or (unsloth_mode == "auto" and ships_unsloth):
        t1 = time.time()
        try:
            import unsloth  # noqa: F401  (import order: unsloth before transformers)
            obs["unsloth_file"] = getattr(unsloth, "__file__", None)
            obs["unsloth_version"] = getattr(unsloth, "__version__", None)
            fn = getattr(unsloth, "is_bfloat16_supported", None)
            obs["unsloth_bf16_supported"] = bool(fn()) if callable(fn) else None
        except BaseException as e:  # noqa: BLE001  (an import can sys.exit)
            obs["unsloth_error"] = f"{type(e).__name__}: {e}"
            obs["unsloth_traceback"] = traceback.format_exc()[-1500:]
        obs["unsloth_seconds"] = round(time.time() - t1, 2)
    return obs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--unsloth", choices = ("auto", "required", "skip"), default = "auto",
                    help = "auto: import unsloth when the checkout ships it; required: always (the venv's copy "
                           "when the checkout has none); skip: never (a venv without unsloth, e.g. Windows ROCm torch only)")
    ap.add_argument("--require-unsloth", action = "store_true", help = "same as --unsloth required")
    args = ap.parse_args()
    if args.require_unsloth:
        args.unsloth = "required"
    checkout = str(Path(args.checkout).resolve())
    if checkout not in sys.path:
        sys.path.insert(0, checkout)
    obs = observe(checkout, args.unsloth)
    obs["state"] = args.state
    obs["unsloth_mode"] = args.unsloth
    obs["require_unsloth"] = args.unsloth == "required"
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
