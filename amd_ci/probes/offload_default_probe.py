#!/usr/bin/env python3
"""Probe: what default offload_layers this checkout picks on the real ROCm card, and on a simulated discrete one."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def _supported(mod):
    fn = getattr(mod, "single_gpu_supports_offload", None) or mod.nvidia_single_gpu_supports_offload
    return fn()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args, _ = ap.parse_known_args()
    obs: dict = {"state": args.state}
    sys.path.insert(0, str(args.checkout / "studio" / "backend"))
    kwargs = dict(full_finetuning = False, use_gradient_checkpointing = "unsloth", gpu_ids = [0])
    try:
        import torch

        obs["torch_version"] = torch.__version__
        obs["torch_hip"] = getattr(torch.version, "hip", None)
        obs["cuda_available"] = torch.cuda.is_available()
        obs["device_count"] = torch.cuda.device_count()
        props = torch.cuda.get_device_properties(0)
        obs["real_props"] = {
            "name": props.name,
            "arch": getattr(props, "gcnArchName", None),
            "is_integrated": getattr(props, "is_integrated", None),
            "total_gib": props.total_memory / 1024**3,
        }
        from core.training import offload_default as od

        obs["module_file"] = od.__file__
        obs["real_supported"] = _supported(od)
        obs["real_default"] = od.default_offload_layers(**kwargs)
        try:
            import utils.hardware.hardware as hw

            devs = (hw.get_backend_visible_gpu_info() or {}).get("devices") or []
            obs["page_unified_memory"] = [d.get("unified_memory") for d in devs]
        except Exception as e:  # noqa: BLE001
            obs["page_error"] = f"{type(e).__name__}: {e}"
        # Same ROCm torch, a discrete RDNA4 / CDNA3 card in place of the APU's properties.
        real_get = torch.cuda.get_device_properties
        sims = {}
        for label, arch, name in (
            ("gfx1201", "gfx1201", "AMD Radeon AI PRO R9700"),
            ("gfx942", "gfx942:sramecc+:xnack-", "AMD Instinct MI300X"),
            ("gfx1151_flag0", "gfx1151", "AMD Radeon 8060S"),
        ):
            torch.cuda.get_device_properties = lambda i, a = arch, n = name: SimpleNamespace(
                is_integrated = 0, gcnArchName = a, name = n
            )
            try:
                sims[label] = od.default_offload_layers(**kwargs)
            finally:
                torch.cuda.get_device_properties = real_get
        obs["simulated_default"] = sims
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
