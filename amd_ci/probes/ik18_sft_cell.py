#!/usr/bin/env python3
"""One tiny bf16 LoRA SFT run on the GPU: per-step losses, grad norms, step times, peak VRAM.
usage: ik18_sft_cell.py --model PATH_OR_ID --out JSON [--steps N]. Writes JSON to --out only."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--steps", type = int, default = 25)
    ap.add_argument("--workdir", required = True)
    a = ap.parse_args()
    R: dict = {"model": a.model, "stage": "import"}

    def dump():
        with open(a.out, "w", encoding = "utf-8") as fh:
            json.dump(R, fh, indent = 1, default = str)

    try:
        import unsloth  # noqa: F401
        from unsloth import FastModel
        import unsloth_zoo
        import torch
        import transformers, trl, peft
        from datasets import Dataset
        from transformers import TrainerCallback
        from trl import SFTConfig, SFTTrainer
        R.update(unsloth_file = unsloth.__file__, unsloth_zoo_file = unsloth_zoo.__file__,
                 versions = {"torch": torch.__version__, "hip": torch.version.hip,
                             "transformers": transformers.__version__, "trl": trl.__version__,
                             "peft": peft.__version__, "python": sys.version.split()[0]},
                 device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                 arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if torch.cuda.is_available() else None)
        R["stage"] = "load"
        dump()
        m, tok = FastModel.from_pretrained(a.model, max_seq_length = 128, load_in_4bit = False, dtype = torch.bfloat16)
        R["model_class"] = type(m).__name__
        m = FastModel.get_peft_model(m, r = 8, lora_alpha = 16, lora_dropout = 0, random_state = 3407,
                                     target_modules = "all-linear")
        R["trainable_params"] = sum(p.numel() for p in m.parameters() if p.requires_grad)
        tt = getattr(tok, "tokenizer", tok)
        if tt.pad_token is None:
            tt.pad_token = tt.eos_token
        texts = [f"Question {i}: what is {i} plus {i}? Answer: {2 * i}. The quick brown fox jumps over the lazy dog {i % 7} times."
                 for i in range(128)]
        ds = Dataset.from_dict({"text": texts})

        class CB(TrainerCallback):
            def __init__(s):
                s.t, s.t0 = [], None

            def on_step_begin(s, *x, **k):
                torch.cuda.synchronize()
                s.t0 = time.perf_counter()

            def on_step_end(s, *x, **k):
                torch.cuda.synchronize()
                s.t.append(time.perf_counter() - s.t0)

        cb = CB()
        cfg = SFTConfig(output_dir = os.path.join(a.workdir, f"sft_{os.getpid()}"), per_device_train_batch_size = 4,
                        gradient_accumulation_steps = 1, max_steps = a.steps, learning_rate = 1e-3, logging_steps = 1,
                        save_strategy = "no", report_to = "none", seed = 3407, dataset_text_field = "text",
                        max_length = 128, bf16 = True, fp16 = False, dataloader_num_workers = 0,
                        pad_to_multiple_of = 128, optim = "adamw_torch", lr_scheduler_type = "linear", warmup_steps = 0)
        tr = SFTTrainer(model = m, processing_class = tt, train_dataset = ds, args = cfg, callbacks = [cb])
        R["stage"] = "train"
        dump()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        tr.train()
        R["train_s"] = round(time.perf_counter() - t, 3)
        R["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        R["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
        hist = [h for h in tr.state.log_history if "loss" in h]
        R["losses"] = [float(h["loss"]) for h in hist]
        R["grad_norms"] = [None if h.get("grad_norm") is None else float(h["grad_norm"]) for h in hist]
        R["step_s"] = [round(x, 5) for x in cb.t]
        st = sorted(cb.t[5:])
        R["median_step_s"] = st[len(st) // 2] if st else None
        import math
        R["finite"] = bool(R["losses"]) and all(math.isfinite(x) for x in R["losses"]) and all(
            g is None or math.isfinite(g) for g in R["grad_norms"])
        R["stage"] = "done"
        R["ok"] = True
    except BaseException as e:  # noqa: BLE001
        R["ok"] = False
        R["error"] = f"{type(e).__name__}: {e}"[:2000]
        R["traceback"] = traceback.format_exc()[-6000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
