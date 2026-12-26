#!/usr/bin/env python3
"""Observe: which sd.cpp build Studio picks on this PC's real Radeon, and what a real ROCm -> picked change leaves."""
import argparse, json, os, subprocess, sys, tempfile, traceback
from pathlib import Path


def libs(root):
    return {p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() == ".dll"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    co = Path(a.checkout).resolve()
    sys.path[:0] = [str(co / "studio" / "backend"), str(co / "studio"), str(co)]
    o = {"state": a.state, "platform": sys.platform}
    tmp = Path(tempfile.mkdtemp(prefix="igpu-", dir=os.environ.get("RUNNER_TEMP")))
    try:
        os.environ["UNSLOTH_STUDIO_HOME"] = str(tmp / "home")
        os.environ.pop("UNSLOTH_SD_CPP_WINDOWS_ROCM", None)
        import torch
        o["hip"] = torch.version.hip
        o["count"] = torch.cuda.device_count()
        o["name"] = torch.cuda.get_device_name(0) if o["count"] else None
        from core.inference import host_pinning, sd_cpp_backend as bk
        import install_sd_cpp_prebuilt as inst
        o["backend_file"] = bk.__file__
        o["integrated"] = [host_pinning.device_integrated_status(i) for i in range(o["count"])]
        o["pick_without_sdk"] = bk.preferred_accelerator("rocm")
        sdk = tmp / "sdk"
        sdk.mkdir()
        (sdk / "hipblas.dll").write_bytes(b"")
        os.environ["PATH"] = str(sdk) + os.pathsep + os.environ["PATH"]
        o["missing_dlls"] = bk.windows_hip_runtime_missing_dlls()
        o["pick_with_sdk"] = bk.preferred_accelerator("rocm")
        os.environ["UNSLOTH_SD_CPP_WINDOWS_ROCM"] = "1"
        o["pick_forced"] = bk.preferred_accelerator("rocm")
        os.environ.pop("UNSLOTH_SD_CPP_WINDOWS_ROCM")
        real = inst._fetch_release
        fixed = json.loads((Path(__file__).parent / "leejet_release.json").read_text(encoding="utf-8"))
        # This box shares an IP with others and runs out of anonymous API calls; the downloads stay real.
        inst._fetch_release = lambda repo, *x, **k: fixed if repo == inst.UPSTREAM_FALLBACK_REPO else real(repo, *x, **k)
        root = inst.default_install_dir()
        o["root"] = str(root)
        # The SDK is only stubbed here, so the ROCm build cannot be started before it is installed.
        os.environ["UNSLOTH_SD_CPP_VERIFY_INSTALL"] = "0"
        inst.install(accelerator="rocm")
        o["libs_rocm"] = libs(root)
        os.environ["UNSLOTH_SD_CPP_VERIFY_INSTALL"] = "1"
        cli = inst.install(accelerator="vulkan")
        o["libs_after"] = libs(root)
        o["record"] = inst.installed_accelerator(root)
        r = subprocess.run([str(cli), "--list-devices"], capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
        o["list_rc"], o["list_devices"] = r.returncode, (r.stdout + r.stderr)[-1500:]
    except BaseException as e:
        o["error"] = f"{type(e).__name__}: {e}"
        o["traceback"] = traceback.format_exc()[-3000:]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(o, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
