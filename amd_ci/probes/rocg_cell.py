#!/usr/bin/env python3
"""ROCG cell: one fixed-shape LoRA / QLoRA run (transformers.Trainer, every row exactly --len tokens), observes
step times, peak memory, losses, grad norms and the block CUDA graph state. JSON to --out, never stdout.

The arm (UNSLOTH_BLOCK_CUDAGRAPHS=0 / 1 / auto, UNSLOTH_BLOCK_CUDAGRAPHS_ROCM) comes from the environment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _block_state():
    m = sys.modules.get("unsloth.models._block_compile")
    if m is None:
        return {"loaded": False}
    st = {"loaded": True, "mode": getattr(m, "_CUDAGRAPH_MODE", None)}
    cg = getattr(m, "_CUDAGRAPH_STATE", {}) or {}
    auto = dict(cg.get("auto") or {})
    auto.pop("first", None)
    st["auto"] = {k: (v if isinstance(v, (int, float, str, type(None))) else str(v)[:300]) for k, v in auto.items()}
    st["off"] = str(cg.get("off"))[:300]
    st["built"] = len(cg.get("built") or ())
    st["ours"] = len(cg.get("ours") or ())
    st["notes"] = sorted(str(n)[:200] for n in (cg.get("notes") or ()))
    st["bucket_stats"] = dict(getattr(m, "BUCKET_STATS", {}) or {})
    st["wrapped_classes"] = sorted(str(getattr(c, "__name__", c)) for c in (getattr(m, "_WRAPPED_CLASSES", None) or ()))
    for fn in ("_auto_platform_reason", "graph_buckets_wanted"):
        f = getattr(m, fn, None)
        try:
            st[fn] = f() if f else "<absent>"
        except Exception as e:  # noqa: BLE001
            st[fn] = f"ERR {e!r}"[:200]
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--model", required = True)
    ap.add_argument("--quant", type = int, default = 16, choices = (4, 16))
    ap.add_argument("--steps", type = int, default = 40)
    ap.add_argument("--bs", type = int, default = 2)
    ap.add_argument("--len", type = int, default = 256)
    ap.add_argument("--rank", type = int, default = 16)
    ap.add_argument("--fast-model", action = "store_true", help = "FastModel instead of FastLanguageModel")
    args = ap.parse_args()
    res: dict = {"argv": sys.argv[1:], "stage": "start",
                 "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_BLOCK")}}
    t0 = time.perf_counter()
    try:
        import unsloth  # noqa: F401  (before transformers)
        from unsloth import FastLanguageModel, FastModel
        import torch
        import transformers
        from transformers import Trainer, TrainingArguments, TrainerCallback

        res["unsloth_file"] = unsloth.__file__
        import unsloth_zoo
        res["unsloth_zoo_file"] = unsloth_zoo.__file__
        p = torch.cuda.get_device_properties(0)
        res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
                           "transformers": transformers.__version__, "device": p.name,
                           "arch": getattr(p, "gcnArchName", None), "torch_file": torch.__file__}
        for m in ("trl", "peft", "bitsandbytes", "triton"):
            try:
                res["versions"][m] = __import__(m).__version__
            except Exception as e:  # noqa: BLE001
                res["versions"][m] = f"ERR {type(e).__name__}"
        cls = FastModel if args.fast_model else FastLanguageModel
        res["stage"] = "load"
        model, tok = cls.from_pretrained(args.model, max_seq_length = max(512, args.len), dtype = torch.bfloat16,
                                         load_in_4bit = args.quant == 4, full_finetuning = False)
        model = cls.get_peft_model(model, r = args.rank, lora_alpha = args.rank, lora_dropout = 0.0,
                                   target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                   random_state = 0)
        g = torch.Generator().manual_seed(0)
        n = args.bs * (args.steps + 2)
        ids = torch.randint(100, 20000, (n, args.len), generator = g)

        class DS(torch.utils.data.Dataset):
            def __len__(self):
                return n

            def __getitem__(self, i):
                return {"input_ids": ids[i], "attention_mask": torch.ones_like(ids[i]), "labels": ids[i].clone()}

        def collate(rows):
            return {k: torch.stack([r[k] for r in rows]) for k in rows[0]}

        class Timer(TrainerCallback):
            def __init__(self):
                self.times, self.t = [], None

            def on_step_begin(self, a, s, c, **kw):
                torch.cuda.synchronize()
                self.t = time.perf_counter()

            def on_step_end(self, a, s, c, **kw):
                torch.cuda.synchronize()
                self.times.append(time.perf_counter() - self.t)

        timer = Timer()
        targs = TrainingArguments(output_dir = str(args.out.parent / (args.out.stem + "_tr")),
                                  per_device_train_batch_size = args.bs, gradient_accumulation_steps = 1,
                                  max_steps = args.steps, learning_rate = 2e-4, logging_steps = 1, bf16 = True,
                                  report_to = "none", seed = 0, save_strategy = "no", warmup_steps = 0,
                                  lr_scheduler_type = "constant", optim = "adamw_torch",
                                  dataloader_num_workers = 0, remove_unused_columns = False)
        tr = Trainer(model = model, args = targs, train_dataset = DS(), data_collator = collate, callbacks = [timer])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        res["stage"] = "train"
        tr.train()
        res["block"] = _block_state()
        logs = [h for h in tr.state.log_history if "loss" in h]
        res["losses"] = [float(h["loss"]) for h in logs]
        res["grad_norms"] = [float(h["grad_norm"]) if h.get("grad_norm") is not None else None for h in logs]
        res["step_times"] = timer.times
        res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
        res["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        st = sorted(timer.times[10:]) or sorted(timer.times)
        res["median_step_s"] = st[len(st) // 2] if st else None
        res["stage"] = "done"
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-4000:]
        try:
            res["block"] = _block_state()
        except Exception:  # noqa: BLE001
            pass
    res["wall_s"] = time.perf_counter() - t0
    args.out.write_text(json.dumps(res, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
