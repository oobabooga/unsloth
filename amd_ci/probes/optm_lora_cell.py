#!/usr/bin/env python3
"""Qwen3-0.6B LoRA r16 (all 7 projections) SFT with optim="muon", 60 steps, this checkout's unsloth.
Per-step loss, median whole-step and optimizer-step time (synchronized hooks on the inner UnslothMuon), engagement
counters. JSON to --out."""
import argparse, json, os, statistics, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--work", required = True)
a = ap.parse_args()
res = {"stage": "start"}


def save():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f, indent = 1, default = str)


try:
    import unsloth
    res["unsloth_file"] = os.path.abspath(unsloth.__file__)
    from unsloth import FastLanguageModel
    import torch, random
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip,
                       "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
    model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B", max_seq_length = 512, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, random_state = 0,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    res["lora_dtypes"] = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
    rng = random.Random(0)
    words = "the a model trains fast on small data with muon and newton schulz steps for every matrix in each layer".split()
    ds = Dataset.from_dict({"text": [" ".join(rng.choice(words) for _ in range(rng.randint(120, 300))) for _ in range(512)]})
    step_ms, opt_ms, st = [], [], {}

    class Timer(TrainerCallback):
        def on_step_begin(self, args, state, control, **kw):
            torch.cuda.synchronize(); st["s"] = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize(); step_ms.append(1e3 * (time.perf_counter() - st["s"]))

    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, callbacks = [Timer()],
        args = SFTConfig(output_dir = os.path.join(a.work, "o"), per_device_train_batch_size = 4, max_steps = 60,
            learning_rate = 2e-4, optim = "muon", logging_steps = 1, seed = 0, report_to = "none", save_strategy = "no",
            dataset_text_field = "text", max_length = 512, packing = False, lr_scheduler_type = "linear", warmup_steps = 5))
    trainer.create_optimizer()
    inner = trainer.optimizer
    while not type(inner).__name__.endswith("Muon") and hasattr(inner, "optimizer"):
        inner = inner.optimizer
    res["optimizer"] = f"{type(inner).__module__}.{type(inner).__name__}"
    def _pre(o, x, k):  # must return None: a returned tuple replaces step()'s (args, kwargs)
        torch.cuda.synchronize(); st["o"] = time.perf_counter()

    def _post(o, x, k):
        torch.cuda.synchronize(); opt_ms.append(1e3 * (time.perf_counter() - st["o"]))

    inner.register_step_pre_hook(_pre)
    inner.register_step_post_hook(_post)
    res["stage"] = "train"
    save()
    trainer.train()
    import unsloth.optimizers.muon as mu
    res["muon_file"] = os.path.abspath(mu.__file__)
    res["calls"] = getattr(mu, "_STACK_APPLY_CALLS", None)
    res["losses"] = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    res["step_ms"] = statistics.median(step_ms[10:])
    res["opt_ms"] = statistics.median(opt_ms[10:])
    res["finite_lora"] = all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad)
    res["stage"] = "done"
except Exception as e:  # noqa: BLE001
    import traceback
    res["error"] = repr(e)
    res["traceback"] = traceback.format_exc()[-3000:]
save()
