#!/usr/bin/env python3
"""Probe: this checkout's Qwen-Image-2.1 ROCm decode tile cap on the real GPU (gfx1151 APU)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state}
    try:
        import torch

        sys.path.insert(0, str(args.checkout / "studio" / "backend"))
        from core.inference import diffusion_vae_tiling as vt
        from core.inference.host_pinning import device_integrated_status

        obs["module_file"] = vt.__file__
        props = torch.cuda.get_device_properties(0)
        obs["arch"] = getattr(props, "gcnArchName", None)
        obs["torch"] = torch.__version__
        obs["total_mib"] = props.total_memory / 2**20
        obs["free_mib"] = torch.cuda.mem_get_info(0)[0] / 2**20
        obs["integrated"] = device_integrated_status(torch.device("cuda", 0))
        vae = type("AutoencoderKLQwenImage21", (), {})()
        vae._unsloth_wide_geometry = (16, 32, 16)
        vae._unsloth_wide_stock_tile = 16
        import torch.nn as nn

        vae.decoder = nn.Linear(2, 2).to("cuda", torch.bfloat16)
        z = torch.zeros(1, 48, 1, 64, 64, device = "cuda", dtype = torch.bfloat16)
        obs["platform_cap"] = vt.decode_platform_cap(vae, z)
        budget = vt.decode_tile_budget(vae, z)
        obs["budget"] = budget
        obs["tiles_1024"] = list(vt.choose_tiles(64, 64, budget))
        obs["has_wide_tile_code"] = hasattr(vt, "_rocm_wide_tile_ok")
        if obs["has_wide_tile_code"]:
            obs["wide_tile_ok"] = vt._rocm_wide_tile_ok(vae, z)
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
