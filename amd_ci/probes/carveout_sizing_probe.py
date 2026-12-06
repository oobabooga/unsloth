#!/usr/bin/env python3
"""Probe: the checkout's real ROCm APU sizing, as-is and with host RAM forced below HIP free."""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

MIB = 1024 * 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "platform": sys.platform}
    try:
        backend = args.checkout / "studio" / "backend"
        sys.path.insert(0, str(backend))
        import torch

        free_b, total_b = torch.cuda.mem_get_info(0)
        props = torch.cuda.get_device_properties(0)
        obs["arch"] = getattr(props, "gcnArchName", None)
        obs["hip_free_mib"] = free_b // MIB
        obs["hip_total_mib"] = total_b // MIB
        obs["torch"] = torch.__version__
        from core.inference import llama_cpp as lc

        B = lc.LlamaCppBackend
        obs["module_file"] = lc.__file__
        obs["unified_ids"] = sorted(B._rocm_unified_memory_gpu_ids())
        obs["avail_mib"] = B._available_system_memory_mib()
        obs["has_pr_reader"] = hasattr(B, "_windows_apu_carve_out_free_mib")

        t = time.monotonic()
        carve = B._igpu_dedicated_memory_bytes(rocm_fallback = False)
        used = B._windows_apu_gpu_used_bytes() if carve and carve > 0 else None
        obs["indep_read_s"] = round(time.monotonic() - t, 3)
        obs["registry_carve_out_mib"] = None if carve is None else int(carve) // MIB
        obs["wddm_used_mib"] = None if used is None else int(used) // MIB
        obs["indep_carve_free_mib"] = (
            None if not carve or used is None else max(0, int(carve) - int(used)) // MIB
        )
        if obs["has_pr_reader"]:
            for k in ("first", "cached"):
                t = time.monotonic()
                obs[f"pr_reader_{k}"] = B._windows_apu_carve_out_free_mib()
                obs[f"pr_reader_{k}_s"] = round(time.monotonic() - t, 3)

        obs["natural"] = [list(g) for g in B._get_gpu_memory_torch(None, False)]
        forced = max(1024, min(obs["hip_free_mib"] - 4096, obs["hip_free_mib"] // 2))
        obs["forced_avail_mib"] = forced
        real_avail = B._available_system_memory_mib
        B._available_system_memory_mib = staticmethod(lambda: forced)
        try:
            if obs["has_pr_reader"]:
                B._WINDOWS_APU_CARVE_OUT_FREE = None
            obs["forced"] = [list(g) for g in B._get_gpu_memory_torch(None, False)]
        finally:
            B._available_system_memory_mib = real_avail
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-3000:]
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
