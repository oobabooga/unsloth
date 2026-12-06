"""Run this state's grouped MoE Triton self-check on the GPU; JSON to --out."""
import argparse
import json
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
a = ap.parse_args()
from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG  # noqa: E402

dev = torch.device("cuda", 0)
p = torch.cuda.get_device_properties(0)
rec = {"arch": getattr(p, "gcnArchName", None), "hip": torch.version.hip, "torch": torch.__version__,
       "triton": getattr(MG.triton, "__version__", None), "mg_file": MG.__file__,
       "self_check_covers_fold": "generic_grouped_mm_lora(" in open(MG.__file__, encoding = "utf-8").read().split(
           "def _self_check_generic", 1)[1].split("\ndef ", 1)[0]}
t = time.time()
try:
    MG._self_check_generic(dev)
    torch.cuda.synchronize()
    rec["self_check"] = "ok"
except Exception as e:  # noqa: BLE001
    rec["self_check"] = f"{type(e).__name__}: {e}"[:600]
rec["self_check_s"] = round(time.time() - t, 2)
MG._GENERIC_SELF_CHECKED.clear()
rec["available"] = bool(MG.triton_grouped_available(dev))
rec["disabled_reason"] = MG._GENERIC_DISABLED_REASON
json.dump(rec, open(a.out, "w", encoding = "utf-8"), indent = 1)
