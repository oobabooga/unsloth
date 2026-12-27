import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

p = argparse.ArgumentParser()
p.add_argument("--checkout", type=Path, required=True)
p.add_argument("--state", required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
backend = a.checkout.resolve() / "studio/backend"
sys.path.insert(0, str(backend))
import torch
from utils.hardware import hardware as hw
from core.inference import diffusion_device as dd, host_pinning
from core.inference.diffusion import DiffusionBackend
from core.inference.video import assert_video_precision_available

assert Path(dd.__file__).resolve().is_relative_to(backend)
assert torch.version.hip and torch.cuda.is_available()
real = torch.cuda.get_device_properties(0)
arch = hw._props_gfx_arch(real)
obs = {"arch": arch, "torch": torch.__version__, "packs": hw._torch_kernel_arch_tokens()}
fam = SimpleNamespace(name="any")
image = DiffusionBackend.__new__(DiffusionBackend)
hw.get_device()
obs["native"] = dd.auto_cuda_ordinal_for_load()
image.assert_precision_available(fam, model_kind="pipeline", gpu_ordinal=0)
assert_video_precision_available(fam, model_kind="pipeline", gpu_ordinal=0)
obs["native_sum"] = torch.arange(10, device="cuda:0").sum().item()
props = [SimpleNamespace(name="uncovered", gcnArchName="gfx1102"), real]
with patch.object(hw, "IS_ROCM", True), patch.object(hw, "get_device", return_value=hw.DeviceType.CUDA), \
     patch.object(hw, "get_parent_visible_gpu_ids", return_value=[0, 1]), \
     patch.object(torch.cuda, "device_count", return_value=2), \
     patch.object(torch.cuda, "get_device_properties", side_effect=props.__getitem__), \
     patch.object(torch.cuda, "get_arch_list", return_value=[arch]), \
     patch.object(host_pinning, "device_integrated_status", return_value=False):
    obs["pick"] = dd.auto_cuda_ordinal_for_load()
    for key, preflight in [("image", image.assert_precision_available), ("video", assert_video_precision_available)]:
        try:
            preflight(fam, model_kind="pipeline", gpu_ordinal=0)
            obs[key] = "accepted"
        except ValueError as exc:
            obs[key] = str(exc)
    if obs["pick"] == 1:
        image.assert_precision_available(fam, model_kind="pipeline", gpu_ordinal=1)
        assert_video_precision_available(fam, model_kind="pipeline", gpu_ordinal=1)
if obs["pick"] == 1:
    obs["selected_sum"] = torch.arange(10, device="cuda:0").sum().item()
a.out.write_text(json.dumps(obs), encoding="utf-8")
