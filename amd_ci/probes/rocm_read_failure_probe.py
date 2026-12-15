#!/usr/bin/env python3
"""Probe: what the Studio llama.cpp GPU sizing returns on this ROCm host, healthy and with the torch
memory read forced to raise (amd-smi skipped so the torch arm runs). Observes only."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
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

        obs["torch"] = torch.__version__
        obs["torch_hip"] = getattr(torch.version, "hip", None)
        obs["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        obs["archs"] = [getattr(torch.cuda.get_device_properties(i), "gcnArchName", None)
                        for i in range(obs["device_count"])]
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = f"{type(e).__name__}: {e}"
    backend = args.checkout / "studio" / "backend"
    sys.path.insert(0, str(backend))
    try:
        import core.inference.llama_cpp as lc
        import utils.hardware as uh

        B = lc.LlamaCppBackend
        obs["module_file"] = lc.__file__
        obs["binary"] = B._find_llama_server_binary()
        obs["amd_smi_rows"] = [list(r) for r in B._get_gpu_memory_amd_smi(None, for_llama_server = True)]
        B._get_gpu_memory_amd_smi = staticmethod(lambda *a, **k: [])
        obs["binary_is_vulkan"] = bool(B._is_vulkan_backend(obs["binary"]))
        # The runner's prebuilt is Vulkan; route as a HIP/ROCm install would so the torch arm runs.
        B._is_vulkan_backend = staticmethod(lambda *a, **k: False)
        clear = getattr(lc, "_load_probe_memo_clear", None)

        def run(tag):
            for fp in (False, True):
                try:
                    obs[f"{tag}_for_llama_server_{fp}"] = [list(r) for r in B._get_gpu_memory(for_llama_server = fp)]
                except Exception as e:  # noqa: BLE001
                    obs[f"{tag}_for_llama_server_{fp}"] = f"ERROR {type(e).__name__}: {e}"
            fn = getattr(B, "_rocm_counts_unsized_discrete_gpu", None)
            obs[f"{tag}_counts_unsized_discrete"] = None if fn is None else fn(obs["binary"])
            flag = getattr(lc, "_TORCH_GPU_READ_FAILED", None)
            obs[f"{tag}_read_failed_flag"] = None if flag is None else flag.get()

        run("healthy")
        real = uh.trusted_mem_get_info

        def boom(*a, **k):
            raise RuntimeError("forced: HIP error: invalid device context")

        uh.trusted_mem_get_info = boom
        try:
            if clear:
                clear()
            run("forced")
        finally:
            uh.trusted_mem_get_info = real
        rows_fn = getattr(B, "_hip_listed_discrete_rows", None)
        if obs["binary"]:
            listed = B._run_list_device_rows(obs["binary"])
            obs["list_devices_raw"] = [list(x) for x in (listed or [])]
            if rows_fn:
                obs["list_devices_discrete_rows"] = rows_fn(listed)
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-3000:]
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
