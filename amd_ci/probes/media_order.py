import argparse
import contextlib
import json
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument("--checkout", type=Path)
p.add_argument("--state")
p.add_argument("--out", type=Path)
a = p.parse_args()
sys.path.insert(0, str(a.checkout / "studio" / "backend"))
from core.inference import finished_images as mod
import torch

data = dict(hip=torch.version.hip, device=torch.cuda.get_device_name(), pixels=[], saved=[])


def save(result, indices, seconds):
    for i in indices:
        frame = result["images"][i]
        cpu = frame.cpu()
        data["pixels"].append([frame.is_cuda, cpu.min().item(), cpu.max().item()])
        yield {"id": str(i)}


batch = mod.FinishedImages(save, "sample")
images = []
keep = mod.ids_kept_in(data["saved"]) if hasattr(mod, "ids_kept_in") else contextlib.nullcontext()
with keep, mod.collecting(batch):
    for i in range(4):
        images.append(torch.full((3, 512, 512), i, device="cuda", dtype=torch.float16))
        batch.offer(images, lambda: {"images": list(images)})
    batch.wait()
    data["running"] = mod.running_ids("sample")
batch._saver.shutdown(wait=True)
data["closed"] = mod.current() is None and not mod.running_ids("sample")
a.out.write_text(json.dumps(data), encoding="utf-8")
