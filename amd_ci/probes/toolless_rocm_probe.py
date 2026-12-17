#!/usr/bin/env python3
"""Probe: on a real gfx1151 box, what does an explicit ROCm choice resolve to once the
ROCm tools (rocminfo / amd-smi) are hidden from this process? Also the real tool pick."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

TOOLS = {"rocminfo", "amd-smi", "hipinfo"}


def _load(checkout: Path):
    sys.path.insert(0, str(checkout / "studio" / "backend"))
    spec = importlib.util.spec_from_file_location(
        "ilp_probe", checkout / "studio" / "install_llama_prebuilt.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ilp_probe"] = mod
    spec.loader.exec_module(mod)
    import utils.hardware.amd as amd  # noqa: PLC0415
    return mod, amd


def _host_dict(h):
    return {
        "has_rocm": h.has_rocm,
        "rocm_gfx_target": h.rocm_gfx_target,
        "rocm_gfx_targets": list(h.rocm_gfx_targets or []),
        "has_amd_gpu_without_rocm": getattr(h, "has_amd_gpu_without_rocm", None),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state}
    try:
        ilp, amd = _load(args.checkout)
        obs["ilp_file"] = ilp.__file__
        obs["amd_file"] = amd.__file__
        obs["kfd_rw"] = os.access("/dev/kfd", os.R_OK | os.W_OK)
        obs["tools_on_host"] = {t: bool(shutil.which(t) or os.access(f"/opt/rocm/bin/{t}", os.X_OK)) for t in TOOLS}
        real = ilp.detect_host()
        obs["real_host"] = _host_dict(real)
        obs["real_blocker"] = amd.rocm_runtime_blocker()

        real_which, real_access = shutil.which, os.access
        shutil.which = lambda name, *a, **k: None if os.path.basename(name) in TOOLS else real_which(name, *a, **k)
        os.access = lambda p, m, *a, **k: False if os.path.basename(os.fspath(p)) in TOOLS else real_access(p, m, *a, **k)
        for v in ("HIP_PATH", "ROCM_PATH"):
            os.environ.pop(v, None)
        try:
            toolless = ilp.detect_host()
            obs["toolless_host"] = _host_dict(toolless)
            for backend in ("rocm", None):
                r = ilp.route_backend_request(
                    backend = backend,
                    published_repo = ilp.DEFAULT_PUBLISHED_REPO,
                    published_release_tag = "probe",
                    host = toolless,
                )
                obs[f"route_{backend or 'auto'}"] = {**_host_dict(r.host), "persist_rocm_gfx": r.persist_rocm_gfx}
            obs["toolless_blocker"] = amd.rocm_runtime_blocker()
        finally:
            shutil.which, os.access = real_which, real_access
    except Exception as e:  # noqa: BLE001
        import traceback
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-3000:]
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
