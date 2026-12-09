#!/usr/bin/env python3
"""Probe: does a packed GGUF far larger than the card get offload_layers = "auto" on this ROCm device?

Observes only: the device's real properties and the checkout's own decision for a sparse 64 GiB .gguf.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

GIB = 1024 ** 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    obs: dict = {"state": args.state}
    try:
        import torch
        props = torch.cuda.get_device_properties(0)
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["arch"] = getattr(props, "gcnArchName", None)
        obs["name"] = getattr(props, "name", None)
        obs["is_integrated"] = int(getattr(props, "is_integrated", -1))
        obs["device_count"] = torch.cuda.device_count()
        obs["free_gib"] = torch.cuda.mem_get_info(0)[0] / GIB
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = f"{type(e).__name__}: {e}"
    try:
        import unsloth  # noqa: F401
        from unsloth.models import gguf_packed as gp
        from unsloth.models._uma_safetensors import is_integrated_unified_memory_gpu
        from unsloth.models._utils import block_swap_load_device

        obs["unsloth_file"] = gp.__file__
        obs["imports_checkout"] = str(Path(gp.__file__).resolve()).startswith(str(args.checkout.resolve()))
        obs["uma_all_integrated"] = bool(is_integrated_unified_memory_gpu())
        obs["load_device"] = block_swap_load_device(None)
        if hasattr(gp, "_rocm_unified_memory_device"):
            obs["rocm_unified_memory_device"] = bool(gp._rocm_unified_memory_device(0))
        with tempfile.TemporaryDirectory(dir = os.environ.get("RUNNER_TEMP")) as d:
            path = Path(d) / "big.gguf"
            with open(path, "wb") as f:
                f.truncate(64 * GIB)
            kwargs = {"gguf_file": path.name, "gguf_packed": True}
            obs["engaged"] = bool(gp.gguf_packed_offload_default(d, kwargs))
            obs["offload_layers"] = kwargs.get("offload_layers")
            # Same call with the UMA check forced off: only the new APU arch check can keep it off.
            os.environ["UNSLOTH_FORCE_UMA"] = "0"
            kwargs = {"gguf_file": path.name, "gguf_packed": True}
            obs["engaged_uma_forced_off"] = bool(gp.gguf_packed_offload_default(d, kwargs))
            os.environ.pop("UNSLOTH_FORCE_UMA", None)
    except Exception as e:  # noqa: BLE001
        obs["probe_error"] = f"{type(e).__name__}: {e}"
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
