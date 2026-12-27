# SPDX-License-Identifier: AGPL-3.0-only
import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch


def observe(checkout):
    studio = (Path(checkout) / "studio").resolve()
    sys.path.insert(0, str(studio))
    import install_python_stack as stack
    import install_llama_prebuilt as llama

    assert Path(stack.__file__).resolve().parent == Path(llama.__file__).resolve().parent == studio
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
                "UNSLOTH_ROCM_GFX_ARCH", "UNSLOTH_EXPECTED_TORCH_TAG",
                "UNSLOTH_TORCH_INDEX_URL", "UNSLOTH_TORCH_INDEX_FAMILY"):
        os.environ.pop(key, None)
    os.environ["UNSLOTH_FORCE_ROCM_TORCH"] = "1"
    result = {"os": sys.platform, "installed": llama._installed_torch_is_rocm()}
    windows = sys.platform == "win32"
    choose = stack._windows_forced_rocm_is_viable if windows else stack._forced_rocm_route_is_viable
    result["native_nvidia_probe"] = stack._has_usable_nvidia_gpu()
    for name, gfx, hip, installed in [
        ("implicit", "gfx1036", "", False), ("explicit", "gfx1036", "0", False),
        ("repair", "gfx1036", "", True), ("discrete", "gfx1201", "", False),
        ("strix", "gfx1151", "", False),
    ]:
        with patch.dict(os.environ, {"HIP_VISIBLE_DEVICES":hip} if hip else {}), patch.multiple(
            stack,
            _has_usable_nvidia_gpu=lambda **kw: True,
            _detect_windows_gfx_arch=lambda: gfx,
            _amd_hardware_is_corroborated=lambda: True,
            _miscomputing_arch_host=lambda: False,
            _infer_linux_amd_gfx_arch=lambda: None,
            _detect_rocm_version=lambda: (7, 0),
            _detect_amd_gfx_codes=lambda **kwargs: [gfx],
            _kfd_gfx_targets=lambda *args, **kwargs: [gfx],
            _installed_torch_version_label=lambda: "2.11.0+rocm7.1" if installed else "2.13.0+cu130",
            _torch_hip_version_on_disk=lambda: "7.1" if installed else "",
        ):
            result[name] = choose()
    with patch.object(llama,"_installed_torch_is_rocm",return_value=False):
        result["automatic_hip"] = llama._rocm_torch_preferred()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["state", "checkout", "out"]:
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    import torch
    total = torch.ones(8, device="cuda").sum().item()
    data = observe(args.checkout)
    data["gpu_total"] = total
    data["hip"] = torch.version.hip
    data["device"] = torch.cuda.get_device_name(0)
    Path(args.out).write_text(json.dumps(data), encoding="utf-8")
