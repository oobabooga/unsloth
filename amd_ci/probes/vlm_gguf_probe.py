#!/usr/bin/env python3
"""Probe: load a tiny vision model on the GPU, train one LoRA step, save_pretrained_gguf, list the files."""
from __future__ import annotations
import argparse, json, os, sys, tempfile, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--checkout", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
args = ap.parse_args()
obs = {"state": args.state, "files": [], "loss": None, "grad_norm": None}
try:
    sys.path.insert(0, str(args.checkout))
    import unsloth, torch
    from unsloth import FastVisionModel
    obs["unsloth_file"] = unsloth.__file__
    model, processor = FastVisionModel.from_pretrained("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", load_in_4bit=False, max_seq_length=128)
    model = FastVisionModel.get_peft_model(model, r=4, lora_alpha=4, finetune_vision_layers=False)
    FastVisionModel.for_training(model)
    obs["device"] = str(next(model.parameters()).device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    ids = getattr(processor, "tokenizer", processor)("The quick brown fox jumps over the lazy dog.", return_tensors="pt").input_ids.to("cuda")
    loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), token_type_ids=torch.zeros_like(ids), labels=ids).loss
    loss.backward()
    obs["loss"] = float(loss)
    obs["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    opt.step()
    work = tempfile.mkdtemp(dir=os.environ.get("RUNNER_TEMP"))
    os.chdir(work)
    result = model.save_pretrained_gguf(os.path.join(work, "tiny"), processor, quantization_method=["bf16", "q8_0"])
    obs["files"] = sorted(os.path.basename(f) for f in result["gguf_files"])
    obs["on_disk"] = all(os.path.isfile(f) for f in result["gguf_files"])
except BaseException:
    obs["error"] = traceback.format_exc()[-3000:]
args.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
