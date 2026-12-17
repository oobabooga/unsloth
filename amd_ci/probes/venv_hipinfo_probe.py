#!/usr/bin/env python3
"""Probe: does each installer probe launch a hipInfo.exe that sits inside the running Python install?

Plants a harmless console exe as <fake venv>\\Scripts\\hipInfo.exe, points the module's sys.prefix /
sys.executable at that venv and puts Scripts first on PATH (setup.ps1 activates the venv). Records
every argv the probes launch plus the arch detect_host / _detect_windows_gfx_arch report on the real
registry + WMI of this host. Observes only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import types
from pathlib import Path


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "os": os.name}
    root = Path(tempfile.mkdtemp(prefix = "venvhip_", dir = os.environ.get("RUNNER_TEMP")))
    venv = root / "venv"
    scripts = venv / "Scripts"
    scripts.mkdir(parents = True)
    stub = scripts / "hipInfo.exe"
    src = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "whoami.exe"
    shutil.copyfile(src, stub)
    obs["stub"] = str(stub)
    fake_sys = types.SimpleNamespace(**{k: getattr(sys, k) for k in dir(sys) if not k.startswith("__")})
    fake_sys.prefix = str(venv)
    fake_sys.executable = str(scripts / "python.exe")
    os.environ["PATH"] = str(scripts) + os.pathsep + os.environ.get("PATH", "")
    for var in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                "UNSLOTH_ROCM_GFX_ARCH", "UNSLOTH_ROCM_GFX_REMEMBERED"):
        os.environ.pop(var, None)
    obs["which_hipinfo"] = shutil.which("hipinfo")
    obs["hip_path"] = os.environ.get("HIP_PATH")

    launched: list[str] = []
    real_popen = subprocess.Popen.__init__

    def rec_init(self, argv, *a, **k):
        first = argv[0] if isinstance(argv, (list, tuple)) else str(argv).split()[0]
        launched.append(str(first))
        return real_popen(self, argv, *a, **k)

    subprocess.Popen.__init__ = rec_init
    for label, rel in (("prebuilt", "studio/install_llama_prebuilt.py"),
                       ("stack", "studio/install_python_stack.py")):
        launched.clear()
        entry: dict = {}
        try:
            mod = load(args.checkout / rel, f"amdci_{label}_{args.state}")
            mod.sys = fake_sys
            if label == "prebuilt":
                host = mod.detect_host()
                entry["has_rocm"] = host.has_rocm
                entry["gfx"] = host.rocm_gfx_target
                entry["gfx_targets"] = list(host.rocm_gfx_targets or [])
                entry["amd_without_rocm"] = host.has_amd_gpu_without_rocm
            else:
                entry["gfx"] = mod._detect_windows_gfx_arch()
        except Exception as e:  # noqa: BLE001
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc()[-3000:]
        entry["launched"] = list(launched)
        entry["ran_venv_hipinfo"] = any(
            os.path.normcase(os.path.abspath(p)) == os.path.normcase(str(stub)) for p in launched
        )
        obs[label] = entry
    subprocess.Popen.__init__ = real_popen
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
