#!/usr/bin/env python3
"""Loads Kokoro through this checkout's preflight and loader: torch says NVIDIA with 2 GB free, Vulkan says AMD."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

MODEL = "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    checkout = args.checkout.resolve()
    out = args.out.resolve()
    obs: dict = {"state": args.state}
    work = Path(os.environ.get("AMD_CI_WORK") or os.environ["RUNNER_TEMP"]).resolve()
    install_dir = work / "audio_cpp_vulkan"
    try:
        done = subprocess.run(
            [sys.executable, "-m", "studio.install_audio_cpp_prebuilt", "--install-dir",
             str(install_dir), "--accelerator", "vulkan"],
            cwd = checkout, capture_output = True, text = True, timeout = 1200,
        )
        obs["install_rc"] = done.returncode
        obs["install_tail"] = (done.stdout + done.stderr)[-1500:]
        os.environ["UNSLOTH_AUDIO_CPP_PATH"] = str(install_dir)
        sys.path.insert(0, str(checkout / "studio" / "backend"))
        os.chdir(checkout / "studio" / "backend")
        import routes.inference as ri
        import utils.hardware as hardware
        import utils.hardware.hardware as hw
        from core.inference import audio_cpp_failures as af
        from core.inference import audio_cpp_server as srv
        from models.inference import LoadRequest
        from utils.models.model_config import ModelConfig

        obs["module_file"] = srv.__file__
        hw.detect_hardware()
        obs["torch_device"] = hardware.get_device().value
        # The runner's torch is a ROCm build; the simulated NVIDIA side needs the flag a CUDA build leaves off.
        hw.IS_ROCM = False
        obs["is_rocm"] = bool(hardware.IS_ROCM)
        binary = srv.find_audio_cpp_server_binary()
        obs["binary"] = binary
        obs["backend"] = srv.select_backend(binary, False) if binary else None
        obs["vulkan_rows"] = srv._vulkan_device_rows(binary) if binary else []
        card = {"mig_corrected": True,
                "devices": [{"index": 0, "vram_total_gb": 8.0, "vram_used_gb": 6.0}]}
        hw.get_visible_gpu_utilization = lambda *a, **k: card
        hw._smi_rows_for_cuda_ordinals = lambda *a, **k: card
        ri._visible_gpu_memory_gb = lambda: {0: (2.0, 8.0)}

        config = ModelConfig.from_identifier(MODEL)
        obs["estimate_gb"] = af.estimate_resident_gb(
            config.audio_cpp.size_bytes, config.audio_cpp.family)
        obs["estimate_compared_with_torch_card"] = af.gpu_estimate_applies(config.audio_type)
        request = LoadRequest(model_path = MODEL)
        try:
            placement = asyncio.run(ri._preflight_native_audio_placement(
                config, request, ri._LoadPlacement(None, None, False, False)))
            obs["preflight"] = {"resolved": placement.resolved_gpu_ids,
                                "required_gb": placement.native_required_gb}
        except Exception as exc:  # noqa: BLE001
            obs["preflight_refused"] = {"status": getattr(exc, "status_code", None),
                                        "detail": str(getattr(exc, "detail", exc))[:600]}
        if "preflight" in obs:
            backend = ri.get_inference_backend()
            obs["loaded"] = bool(backend.load_model(config = config, max_seq_length = 2048,
                                                    gpu_ids = placement.resolved_gpu_ids))
            entry = backend.models.get(backend.active_model_name) or {}
            obs["entry"] = {k: entry.get(k) for k in
                            ("audio_type", "audio_cpu", "audio_device_fallback", "gpu_ids")}
            backend.unload_model(backend.active_model_name)
            backend._shutdown_subprocess()
    except Exception:  # noqa: BLE001
        obs["error"] = traceback.format_exc()[-3000:]
    out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
