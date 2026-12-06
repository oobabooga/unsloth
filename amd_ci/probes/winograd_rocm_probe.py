#!/usr/bin/env python3
"""Probe: does this checkout's VAE Winograd gate (eligible / _plan_race) route a real gfx1151 bf16 conv3d onto the
CUDA-only kernel? Read twice: the wheel as shipped, and with torch.version.hip cleared the way AMD SDK / Radeon
wheels ship it (the ROCm tag stays in the real __version__)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def read(w, torch) -> dict:
    x = torch.zeros((1, 8, 4, 4, 8), dtype = torch.bfloat16, device = "cuda").to(memory_format = torch.channels_last_3d)
    k = torch.zeros((16, 8, 3, 3, 3), dtype = torch.bfloat16, device = "cuda")
    vae = type("AutoencoderKLWan", (), {"_unsloth_vae_fused_installed": 1})()
    out: dict = {}
    w._plan_race(vae, out)
    return {"eligible": bool(w.eligible(x, k)), "race_skip": out.get("skip"), "x_stride1": x.stride(1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state}
    try:
        import torch

        obs["torch_version"] = torch.__version__
        obs["version_hip"] = getattr(torch.version, "hip", None)
        obs["cuda_available"] = torch.cuda.is_available()
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        sys.path.insert(0, str(args.checkout / "studio" / "backend"))
        from core.inference import diffusion_vae_winograd as w

        obs["module_file"] = w.__file__
        obs["as_shipped"] = read(w, torch)
        real_hip = torch.version.hip
        torch.version.hip = None
        try:
            obs["hip_unset"] = read(w, torch)
        finally:
            torch.version.hip = real_hip
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"[:400]
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
