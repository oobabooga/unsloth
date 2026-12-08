#!/usr/bin/env python3
"""Probe: the DFlash2 default draft depth this checkout's Studio backend picks on the real host.

Only the llama-server binary questions are answered for it (ROCm build, DFlash capable); the APU /
integrated-SoC detection reads the real torch + device. Observes only; criteria judge."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
import traceback
from pathlib import Path


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _dflash_gguf(path: Path, block_size: int = 8) -> str:
    kvs = [_s("general.architecture") + struct.pack("<I", 8) + _s("dflash"),
           _s("dflash.block_size") + struct.pack("<II", 4, block_size)]
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    return str(path)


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
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["gpu_available"] = torch.cuda.is_available()
        if obs["gpu_available"]:
            p = torch.cuda.get_device_properties(0)
            obs["arch"] = getattr(p, "gcnArchName", None)
            obs["is_integrated"] = getattr(p, "is_integrated", None)
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = f"{type(e).__name__}: {e}"
    try:
        backend_dir = args.checkout / "studio" / "backend"
        sys.path.insert(0, str(backend_dir))
        import core.inference.llama_cpp as lc  # noqa: PLC0415
        obs["llama_cpp_file"] = lc.__file__
        caps = {"found": True, "mtp_token": "draft-mtp", "supports_mtp": True, "supports_dspark": True,
                "supports_dflash": True, "supports_eagle3": True, "mtp_probe_inconclusive": False,
                "ngram_mod_flavor": "new", "supports_ngram_mod": True,
                "spec_draft_n_max_flag": "--spec-draft-n-max"}
        B = lc.LlamaCppBackend
        B.probe_server_capabilities = classmethod(lambda cls, binary = None: caps)
        b = B()
        b._nextn_predict_layers = None
        b._architecture = "qwen4exp"
        b._is_vulkan_backend = lambda *a, **k: False
        b._is_sycl_only_backend = lambda *a, **k: False
        b._installed_ggml_backends = lambda *a, **k: {"hip"}
        obs["rocm_unified_ids"] = sorted(B._rocm_unified_memory_gpu_ids())
        obs["amd_apu"] = bool(b._amd_apu_wants_unified_memory())
        obs["mtp_backend"] = b._mtp_draft_gpu_backend("/fake/llama-server")
        if hasattr(b, "_dflash_draft_gpu_backend"):
            obs["dflash_backend"] = b._dflash_draft_gpu_backend("/fake/llama-server")
        drafter = _dflash_gguf(Path(tempfile.mkdtemp()) / "dflash-Qwen4-test-Q8_0.gguf")
        for spilled in (False, True):
            flags = b._build_speculative_flags(
                speculative_type = "dflash", spec_draft_n_max = None, extra_args = None,
                model_identifier = "org/qwen4-test-gguf", model_path = None, gpus = True,
                binary = "/fake/llama-server", dflash_draft_path = drafter, spilled = spilled)
            flags = [str(f) for f in flags]
            obs["flags_spilled" if spilled else "flags"] = flags
            key = "depth_spilled" if spilled else "depth"
            obs[key] = int(flags[flags.index("--spec-draft-n-max") + 1]) if "--spec-draft-n-max" in flags else None
    except Exception as e:  # noqa: BLE001
        obs["backend_error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-3000:]
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
