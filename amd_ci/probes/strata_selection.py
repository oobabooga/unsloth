import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

parser = argparse.ArgumentParser()
parser.add_argument("--checkout", type=Path)
parser.add_argument("--state")
parser.add_argument("--out", type=Path)
a = parser.parse_args()
backend = a.checkout.resolve() / "studio/backend"
sys.path.insert(0, str(backend))
from core.inference import engine_install, engine_strata, managed_engine as m
from utils import hf_cache_settings
from utils.hardware import hardware as hw

assert Path(m.__file__).resolve().is_relative_to(backend)
out = {"os": sys.platform, "actual": m._windows_amd_adapter_names()}
if os.environ.get("AMD_CI_STATE_CHECKOUTS"):
    import torch
    out["hip"] = torch.version.hip
    out["device"] = torch.cuda.get_device_name(0)
    out["sum"] = torch.arange(8, device="cuda").sum().item()
    out["actual_ids"] = [d["index"] for d in hw.get_backend_visible_gpu_info()["devices"]]

card, apu = "AMD Radeon AI PRO R9700", "AMD Radeon(TM) Graphics"
for var in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
    os.environ.pop(var, None)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    model = root / "model.gguf"
    model.write_bytes(b"GGUF")
    engine_install.engine_root = lambda: root
    hf_cache_settings.get_hf_cache_paths = lambda: SimpleNamespace(hub_cache=root/"hub", source="default")
    m.profile = lambda engine: {"platform": "rocm"}
    m.support_reason = lambda *args: None
    m._mig_rows = lambda ids: None
    m.installed = lambda engine: {"profile_digest": "ok"}
    m.profile_digest = lambda engine: "ok"
    m.stale = lambda info: False
    def run(names, devices, picked):
        m._windows_amd_adapter_names = lambda: names
        hw.get_backend_visible_gpu_info = lambda: {"devices": [
            dict(index=i, name=name, unified_memory=name == apu) for i, name in enumerate(devices)]}
        m.resolve_requested_gpu_ids = lambda ids: list(ids or range(len(devices)))
        ids = m.validate_load("strata", SimpleNamespace(gpu_ids=picked, gguf_variant="Q4_K_M"))
        args, _, _ = m.ManagedEngine("strata")._server_command(
            {"path":str(root/"strata"),"platform":"rocm"}, {"HF_HUB_CACHE":str(root/"hub")},
            ids, {}, "org/model-GGUF", str(model), 8000, None)
        return [ids, *[args[i:i+2] for i,v in enumerate(args) if v in ("--gpu", "--set")]]
    with patch.object(engine_strata.platform, "system", return_value="Windows"):
        out["swapped"] = run([apu, card], [card, apu], [0])
        out["reverse"] = run([card, apu], [apu, card], None)
        out["missing"] = run([apu, card], [card], [0])
        out["aligned"] = run([card, apu], [card, apu], [0])
        out["chosen"] = run([apu, card], [card, apu], [1])
        out["multiple"] = run([apu, card, card], [card, card, apu], None)
        out["failed"] = run(None, [card], [0])
        with patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "0"}):
            out["masked"] = run([apu, card, card], [card], [0])
a.out.write_text(json.dumps(out), encoding="utf-8")
print(out)
