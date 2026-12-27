import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout", type=Path)
p.add_argument("--out", type=Path)
args = p.parse_args()
backend = (args.checkout / "studio/backend").resolve()
sys.path.insert(0, str(backend))
import torch
from utils.hardware import hardware, amd
from core.inference import engine_install as engine

out = dict(arch=torch.cuda.get_device_properties(0).gcnArchName, hip=torch.version.hip,
           calc=torch.arange(5, device="cuda").sum().item(),
           local=Path(engine.__file__).resolve().is_relative_to(backend))
hardware.detect_hardware()
out.update(platform=engine.gpu_platform(), visible=hardware.get_parent_visible_gpu_ids(),
           kfd=amd.amd_kfd_gpu_gfx_targets(), real=engine.support_reason("strata"),
           picked=engine.support_reason("strata",0))
with tempfile.TemporaryDirectory() as root:
    node = Path(root) / "1"
    node.mkdir()
    def gpu(d, version):
        (d/"properties").write_text(f"vendor_id 4098\nsimd_count 16\ngfx_target_version {version}\n", encoding="utf-8")
    gpu(node, 90012)
    read = amd.amd_kfd_gpu_gfx_targets
    with patch.object(amd, "amd_kfd_gpu_gfx_targets", lambda: read(root)):
        out["sim_apu"] = engine.status("strata")["unsupported_reason"]
        (Path(root)/"2").mkdir()
        gpu(Path(root)/"2",110501)
        for mask in ("0","1","0,1"):
            with patch.dict(os.environ, {"HIP_VISIBLE_DEVICES":mask}):
                out["sim_"+mask] = engine.status("strata")["unsupported_reason"]
args.out.write_text(json.dumps(out), encoding="utf-8")
print(out)
