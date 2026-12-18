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


def build_moe(d: Path, layers: int, tokenizer_src: str) -> None:
    """Random Qwen3-30B-A3B-shaped MoE (hidden 2048, 128 experts, top-8, moe_intermediate 768), bf16, seeded."""
    if (d / "config.json").is_file():
        return
    import torch
    import transformers
    d.mkdir(parents = True, exist_ok = True)
    tok = transformers.AutoTokenizer.from_pretrained(tokenizer_src)
    cfg = transformers.Qwen3MoeConfig(vocab_size = 151936, hidden_size = 2048, intermediate_size = 6144,
                                      num_hidden_layers = layers, num_attention_heads = 32, num_key_value_heads = 4,
                                      head_dim = 128, moe_intermediate_size = 768, num_experts = 128,
                                      num_experts_per_tok = 8, decoder_sparse_step = 1, norm_topk_prob = True,
                                      max_position_embeddings = 4096, tie_word_embeddings = False)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype = torch.bfloat16)
    model.save_pretrained(str(d), max_shard_size = "2GB", safe_serialization = True)
    tok.save_pretrained(str(d))
    del model


def _moe_state(model):
    st = {}
    try:
        import unsloth_zoo.temporary_patches.moe_gc_keep_base as kb
        st["keep_base_stats"] = dict(kb.KEEP_BASE_STATS)
        st["keep_base_enabled"] = kb.keep_base_enabled()
    except Exception as e:  # noqa: BLE001
        st["keep_base_err"] = repr(e)[:200]
    try:
        from unsloth_zoo.temporary_patches import moe_utils as mu
        st["backend"] = mu.select_moe_backend()
    except Exception as e:  # noqa: BLE001
        st["backend_err"] = repr(e)[:200]
    st["outside_modules"] = sum(1 for m in model.modules() if getattr(m, "_unsloth_block_outside", False))
    st["expert_lora_params"] = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "expert" in n)
    st["lora_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    st["param_classes"] = sorted({type(p).__name__ for p in model.parameters()})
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
    ap.add_argument("--moe-build", default = "", help = "build a random Qwen3-30B-A3B-shaped MoE here (--moe-layers)")
    ap.add_argument("--moe-layers", type = int, default = 4)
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
        if args.moe_build:
            res["stage"] = "build"
            build_moe(Path(args.moe_build), args.moe_layers, args.model)
            args.model = args.moe_build
            cls = FastModel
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
        res["moe"] = _moe_state(model) if args.moe_build else None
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
