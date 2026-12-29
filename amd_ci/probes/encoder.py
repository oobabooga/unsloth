# SPDX-License-Identifier: AGPL-3.0-only
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--state")
parser.add_argument("--checkout", type=Path)
parser.add_argument("--out", type=Path)
args = parser.parse_args()
root = args.checkout.resolve() / "studio/backend"
sys.path.insert(0, str(root))
from core.inference import gpu_arbiter as arb, gpu_residency as gr
from core.inference.diffusion_memory import calibrated_image_activation

assert Path(gr.__file__).resolve().is_relative_to(root)
encoder = torch.nn.Linear(1024, 1024, bias=False, dtype=torch.float32).to("cuda")
assert encoder.weight.device.type == "cuda"
engine = SimpleNamespace(_state=SimpleNamespace(pipe=SimpleNamespace(components={"text_encoder": encoder})))
need = gr.MediaNeed({0: 18}, weights_mib=12, headroom_mib=6, kind="image")
need.text_encoder_mib = 4
results = []
with patch.object(gr, "_media_engine", return_value=engine):
    for device in ("cuda", "cpu", "cuda"):
        encoder.to(device)
        torch.cuda.synchronize()
        assert encoder.weight.device.type == device
        results.append(gr._weights_on_card_mib(arb.DIFFUSION, need, 0))
obs = dict(state=args.state, gpu=torch.cuda.get_device_name(), measured=results)
sdxl = gr.MediaNeed({0: 10745}, weights_mib=6775, headroom_mib=3970, kind="image")
sdxl.planner = dict(runtime_headroom_mib=8192, calibrated_activation=calibrated_image_activation("sdxl"))
zimage = gr.MediaNeed({0: 16416}, weights_mib=10200, headroom_mib=6216, kind="image")
zimage.companion_mib = 6000
zimage.text_encoder_mib = 5000
zimage.planner = dict(runtime_headroom_mib=6963, calibrated_activation=calibrated_image_activation("z-image"))
obs["placements"] = [gr._keeps_transformer_resident(need, 0, free, 24564)
                     for need, free in [(sdxl, 14500), (sdxl, 24000), (zimage, 17800)]]
args.out.parent.mkdir(exist_ok=True, parents=True)
args.out.write_text(json.dumps(obs), encoding="utf-8")
