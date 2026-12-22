#!/usr/bin/env python3
"""Probe: three real GRPO steps on the GPU with this checkout's built-in numeric reward, per kind of reference answer."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import traceback
from pathlib import Path

GOLD = {"plain": "72", "power": r"3 \times 10^{6}"}
# Known completions for the first two rows of every batch: the right value and the bare exponent.
KNOWN = {"plain": ["72", "6"], "power": ["3000000", "6"]}


def run(kind: str, model_name: str, module) -> dict:
    import torch
    import transformers
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel

    transformers.set_seed(3407)
    model, tok = FastLanguageModel.from_pretrained(
        model_name, max_seq_length = 512, load_in_4bit = False, dtype = torch.bfloat16
    )
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 8, random_state = 3407)
    real = module.build_reward_functions([{"type": "numeric_match"}])[0][0]
    calls = []

    def numeric(prompts = None, completions = None, **kwargs):
        rows = list(completions)
        rows[:2] = KNOWN[kind]
        calls.append(real(prompts = prompts, completions = rows, **kwargs))
        return calls[-1]

    prompt = [{"role": "user", "content": "Reply with a number."}]
    data = Dataset.from_list([{"prompt": prompt, "answer": GOLD[kind]}] * 16)
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as out:
        trainer = GRPOTrainer(
            model = model, processing_class = tok, reward_funcs = [numeric], train_dataset = data,
            args = GRPOConfig(
                output_dir = out, max_steps = 3, per_device_train_batch_size = 4, num_generations = 4,
                max_completion_length = 32, logging_steps = 1, report_to = "none", seed = 3407,
                learning_rate = 1e-4, bf16 = True, save_strategy = "no",
            ),
        )
        trainer.train()
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    res = {"rewards": calls, "loss": losses, "steps": trainer.state.global_step,
           "device": str(next(model.parameters()).device),
           "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    del trainer, model
    torch.cuda.empty_cache()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
    args = ap.parse_args()
    backend = str(Path(args.checkout).resolve() / "studio" / "backend")
    sys.path[:0] = [str(Path(args.checkout).resolve()), backend]
    obs: dict = {"state": args.state}
    try:
        import unsloth  # noqa: F401  (before transformers and trl)
        import torch
        obs["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        import importlib.util
        spec = importlib.util.spec_from_file_location("grpo_under_test", backend + "/core/training/grpo.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        obs["module"] = module.__file__
        for kind in GOLD:
            obs[kind] = run(kind, args.model, module)
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-3000:]
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
