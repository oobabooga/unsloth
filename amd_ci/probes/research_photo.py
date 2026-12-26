from __future__ import annotations
import argparse
import ast
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from transformers import Gemma4ImageProcessor

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout", type=Path)
p.add_argument("--out", type=Path)
a = p.parse_args()
backend = a.checkout / "studio/backend"
sys.path.insert(0, str(backend))
source = backend / "core/inference/inference.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
for name in ("_screenshot_kwargs", "image_tokens"):
    node, = (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"))

observations = []

class Processor:
    image_processor = Gemma4ImageProcessor(max_soft_tokens=280)

    def apply_chat_template(self, *args, **kwargs):
        return "."

    def __call__(self, text, images=None, images_kwargs=None, **kwargs):
        count = 0
        if images:
            result = self.image_processor(images=images, return_tensors="pt", device="cuda", **(images_kwargs or {}))
            pixels = result["pixel_values"]
            observations.append([pixels.is_cuda, bool(torch.isfinite(pixels).all())])
            count = int(result["num_soft_tokens_per_image"][0])
        return {"input_ids": torch.zeros((1, count + 2), dtype=torch.long, device="cuda")}

processor = Processor()
model = SimpleNamespace(models={"m": {"processor": processor}}, active_model_name="m")
rows = []
for size in ((1008, 560), (800, 600)):
    shot = image_tokens(model, *size)
    flags = {"screenshot": False} if "screenshot" in inspect.signature(image_tokens).parameters else {}
    photo = image_tokens(model, *size, **flags)
    expected = processor.image_processor(images=[Image.new("RGB", size)], return_tensors="pt")
    rows.append([shot, photo, int(expected["num_soft_tokens_per_image"][0])])
obs = dict(state=a.state, hip=torch.version.hip, name=torch.cuda.get_device_name(), pixels=observations, counts=rows)
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(obs), encoding="utf-8")
