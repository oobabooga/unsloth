#!/usr/bin/env python3
"""Vision messages rows, formatted by Studio for the owner and for a managed account, collated and trained for
a few steps on the GPU. Observes only (criteria/vision_rows_train.py judges)."""

import argparse
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
args = ap.parse_args()
checkout = Path(args.checkout).resolve()
backend = checkout / "studio" / "backend"
sys.path[:0] = [str(backend), str(checkout)]
tmp = Path(tempfile.mkdtemp())
os.environ["UNSLOTH_STUDIO_HOME"] = str(tmp / "studio")
STEPS = 5


def train(rows, trainer_cls, model_id):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed

    set_seed(3407)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype = dtype).to(device)
    collator = trainer_cls(model, AutoProcessor.from_pretrained(model_id))
    opt = torch.optim.AdamW(model.parameters(), lr = 1e-3)
    losses, pixels = [], 0
    for _ in range(STEPS):
        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in collator(json.loads(json.dumps(rows))).items()}
        pixels += int(batch["pixel_values"].numel())
        loss = model(**batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.detach()))
    return {"losses": losses, "pixels": pixels, "device": device}


def observe():
    if __import__("torch").cuda.is_available():
        import unsloth  # noqa: F401
    import torch
    from PIL import Image
    from unsloth_zoo.vision_utils import UnslothVisionDataCollator

    from auth import policy
    from utils.account_context import OWNER, AccountContext, run_as
    from utils.datasets import format_conversion
    from utils.datasets.dataset_utils import format_and_template_dataset
    from utils.paths import storage_roots

    policy.installation_is_multi_user = lambda: True
    obs = {"hip": getattr(torch.version, "hip", None), "gpu": torch.cuda.is_available(),
           "backend_file": format_conversion.__file__}
    for name, account in (("owner", OWNER), ("managed", AccountContext("a" * 32, "alice"))):
        folder = run_as(account, storage_roots.dataset_uploads_root)
        folder.mkdir(parents = True, exist_ok = True)
        rows = []
        for i, colour in enumerate(((200, 40, 40), (40, 200, 40))):
            path = folder / f"square {i}.png"
            Image.new("RGB", (56, 56), colour).save(path)
            rows.append({"messages": [
                {"role": "user", "content": [{"type": "image", "image": str(path)}, {"type": "text", "text": "Colour?"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "red" if i == 0 else "green"}]}]})
        out = run_as(account, format_and_template_dataset, rows, model_name = "tiny-vlm", tokenizer = None,
                     is_vlm = True, format_type = "auto")
        obs[name] = {"formatted": bool(out["success"]), "errors": out["errors"]}
        if out["success"]:
            obs[name].update(train(list(out["dataset"]), UnslothVisionDataCollator,
                                   "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"))
    return obs


try:
    result = observe()
except BaseException as e:  # noqa: BLE001
    result = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2500:]}
result["state"], result["checkout"] = args.state, str(checkout)
args.out.parent.mkdir(parents = True, exist_ok = True)
args.out.write_text(json.dumps(result, indent = 2), encoding = "utf-8")
